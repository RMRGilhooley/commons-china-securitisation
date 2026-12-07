"""Stage 22_roles: join dated roles to every entry (sitting date + Members API id).

Input   interim/clean/entries_<year>.parquet              (stage 20_clean)
        raw/members_api/<id>.json                          (fetched by step "fetch")
        04_Data/Codebook/pps_spells.csv                     (PPS spells, robustness only; optional)
        04_Data/Derived/roles/dob.csv                       (dates of birth, stage 22d)
        04_Data/Derived/roles/seat_results.csv              (winning candidacies, stage 22c)
Output  derived/roles/spells.parquet                        (step "spells")
        interim/roles/roles_<year>.parquet                  (step "shard"; one row per entry)
        06_Outputs/Tables/roles_summary.csv, roles_gov_posts.csv, roles_china_monthly_by_group.csv

Group coding (mutually exclusive, by precedence): government frontbench (any government post,
i.e. minister or whip) > Opposition frontbench (an opposition post while the Member's party is the
Official Opposition) > select committee member (Foreign Affairs or Defence Committee, incl. their
sub-committees) > all other MPs. ISC membership is a separate indicator. Two alternative codings
for robustness: "ministers only" (whips -> next rule down) and "with PPSs" (PPS counts as government
frontbench). Roles are joined by sitting date, never by MP identity alone.

Controls (H3): age in years on the sitting date (date of birth at the precision found; month -> 15th,
year -> 1 July; see roles.wiki.choose_dob); margin_pp and three_way from the latest election the Member won on or before the date
(general or by-election); is_speaker for the Speaker's seat.
"""
from __future__ import annotations

import io
import logging
from collections import defaultdict
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .. import manifest
from ..config import ROOT
from ..ingest.http import atomic_write_bytes
from ..ingest.pipeline import n_shards, shard_year
from . import members

log = logging.getLogger(__name__)
PRODUCER = "05_SRC/scripts/22_roles.py"
GROUPS = ["government_frontbench", "opposition_frontbench", "select_committee", "other"]
OUT_COLS = ["record_id", "date", "arena", "person_id", "datadotparl_id", "roles_found", "group",
            "group_ministers_only", "group_with_pps", "gov_post", "gov_whip_only", "opp_frontbench",
            "select_committee", "isc", "pps", "party", "tenure_years", "age_years", "margin_pp", "three_way",
            "last_election", "is_speaker"]


def _covers(start: str | None, end: str | None, d: str) -> bool:
    return (start is None or start <= d) and (end is None or d <= end)


class RoleIndex:
    """Dated spells per Member, queried by (datadotparl_id, ISO date)."""

    def __init__(self, spells: pd.DataFrame, params: dict, pps: pd.DataFrame | None = None,
                 dob: dict[str, str] | None = None, seats: pd.DataFrame | None = None):
        r = params["roles"]
        self.sc = set(r["select_committees"])
        self.isc = r["isc"]
        self.opp_periods = [(p["start"], p["end"], set(p["parties"])) for p in r["official_opposition"]]
        self.by_id: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        for row in spells.itertuples(index=False):
            end = row.end if isinstance(row.end, str) and row.end else None
            start = row.start if isinstance(row.start, str) and row.start else None
            self.by_id[row.datadotparl_id][row.kind].append((start, end, row.name, bool(row.whip)))
        self.pps: dict[str, list] = defaultdict(list)
        if pps is not None:
            for row in pps.itertuples(index=False):
                self.pps[str(row.datadotparl_id)].append((row.start, row.end if isinstance(row.end, str) and row.end else None))
        self.dob = dob or {}
        self.seats: dict[str, list] = defaultdict(list)
        if seats is not None:
            for row in seats.sort_values("polling_on").itertuples(index=False):
                if isinstance(row.datadotparl_id, str):
                    self.seats[row.datadotparl_id].append((row.polling_on, row.margin_pp, bool(row.three_way), bool(row.is_speaker)))
        self._cache: dict[tuple[str, str], dict] = {}

    def age_years(self, mid: str | None, d: str) -> float | None:
        b = self.dob.get(mid or "")
        return round((date.fromisoformat(d) - date.fromisoformat(b)).days / 365.25, 3) if b else None

    def seat(self, mid: str | None, d: str) -> tuple:
        won = [s for s in self.seats.get(mid or "", []) if s[0] <= d]
        return won[-1] if won else (None, None, None, None)

    def party(self, mid: str, d: str) -> str | None:
        hits = [s for s in self.by_id[mid]["party"] if _covers(s[0], s[1], d)]
        return max(hits, key=lambda s: s[0] or "")[2] if hits else None

    def official_opposition(self, d: str) -> set[str]:
        for start, end, parties in self.opp_periods:
            if _covers(start, end, d):
                return parties
        return set()

    def tenure_years(self, mid: str, d: str) -> float:
        dd, days = date.fromisoformat(d), 0
        for start, end, _, _ in self.by_id[mid]["commons"]:
            if start is None or start > d:
                continue
            e = min(date.fromisoformat(end), dd) if end else dd
            days += max((e - date.fromisoformat(start)).days, 0)
        return round(days / 365.25, 3)

    def assign(self, mid: str | None, d: str) -> dict:
        key = (mid or "", d)
        if key in self._cache:
            return self._cache[key]
        found = bool(mid) and mid in self.by_id
        s = self.by_id[mid] if found else {}
        gov = [x for x in s.get("government_post", []) if _covers(x[0], x[1], d)]
        gov_post = bool(gov)
        gov_whip_only = gov_post and all(x[3] for x in gov)
        party = self.party(mid, d) if found else None
        opp = bool(party in self.official_opposition(d) and
                   any(_covers(x[0], x[1], d) for x in s.get("opposition_post", [])))
        comm = [x for x in s.get("committee", []) if _covers(x[0], x[1], d)]
        sc = any(x[2] in self.sc for x in comm)
        isc = any(x[2] == self.isc for x in comm)
        pps = bool(mid) and any(_covers(a, b, d) for a, b in self.pps.get(mid, []))

        def group(gov_flag: bool) -> str:
            return ("government_frontbench" if gov_flag else "opposition_frontbench" if opp
                    else "select_committee" if sc else "other")

        out = {"roles_found": found, "group": group(gov_post),
               "group_ministers_only": group(gov_post and not gov_whip_only),
               "group_with_pps": group(gov_post or pps), "gov_post": gov_post,
               "gov_whip_only": gov_whip_only, "opp_frontbench": opp, "select_committee": sc, "isc": isc,
               "pps": pps, "party": party, "tenure_years": self.tenure_years(mid, d) if found else None}
        last, margin, three, speaker = self.seat(mid, d)
        out.update({"age_years": self.age_years(mid, d), "margin_pp": margin, "three_way": three,
                    "last_election": last, "is_speaker": speaker})
        self._cache[key] = out
        return out


# ---------------------------------------------------------------------------------------------
def _dirs(paths: dict) -> dict[str, Path]:
    return {"clean": Path(paths["interim"]) / "clean", "out": Path(paths["interim"]) / "roles",
            "derived": Path(paths["derived"]) / "roles", "tables": Path(paths["outputs"]) / "Tables"}


def _register(path: Path, note: str, sample: bool) -> None:
    if not sample:
        manifest.register(path, PRODUCER, note)


def corpus_member_ids(params: dict, paths: dict, *, sample: bool = False) -> list[str]:
    ids: set[str] = set()
    for k in range(n_shards(params)):
        f = _dirs(paths)["clean"] / f"entries_{shard_year(params, k)}.parquet"
        if not f.exists():
            if sample:
                continue
            raise FileNotFoundError(f"{f} missing: run stage 20_clean first")
        col = pq.read_table(f, columns=["datadotparl_id"]).column(0).to_pylist()
        ids.update(str(x) for x in col if x)
    return sorted(ids, key=int)


def run_fetch(params: dict, paths: dict, *, sample: bool = False, limit: int | None = None,
              force: bool = False) -> int:
    ids = corpus_member_ids(params, paths, sample=sample)
    if limit:
        ids = ids[:limit]
    log.info("%d Members in the corpus", len(ids))
    return members.fetch_biographies(params, paths, ids, force=force)


def run_spells(params: dict, paths: dict, *, sample: bool = False) -> Path:
    ids = corpus_member_ids(params, paths, sample=sample)
    if sample:
        ids = [i for i in ids if (members.raw_dir(paths) / f"{i}.json").exists()]
    spells = members.build_spells(params, paths, ids)
    out = _dirs(paths)["derived"] / ("spells_sample.parquet" if sample else "spells.parquet")
    buf = io.BytesIO()
    spells.to_parquet(buf, index=False)
    atomic_write_bytes(out, buf.getvalue())
    _register(out, f"dated role spells: {len(spells)} rows, {spells['datadotparl_id'].nunique()} Members", sample)
    log.info("spells: %s", spells["kind"].value_counts().to_dict())
    return out


def load_index(params: dict, paths: dict, *, sample: bool = False) -> RoleIndex:
    f = _dirs(paths)["derived"] / ("spells_sample.parquet" if sample else "spells.parquet")
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: run step 'spells' first")
    pps_path = ROOT / params["roles"]["pps_spells"]
    pps = pd.read_csv(pps_path, dtype=str) if pps_path.exists() else None
    if pps is None:
        log.warning("%s not found: PPS coding (robustness only) left empty", pps_path)
    return RoleIndex(pd.read_parquet(f), params, pps, load_dob(), load_seats(params))


def load_dob() -> dict[str, str]:
    """datadotparl_id -> date of birth as a point date (stage 22d: Wikidata with precision, then supplement)."""
    f = ROOT / "04_Data" / "Derived" / "roles" / "dob.csv"
    if not f.exists():
        log.warning("%s not found: age left empty (run 22d_dob.py)", f)
        return {}
    d = pd.read_csv(f, dtype=str)
    return dict(zip(d["datadotparl_id"], d["dob_point"]))


def load_seats(params: dict) -> pd.DataFrame | None:
    f = ROOT / params["roles"]["elections"]["seat_results"]
    if not f.exists():
        log.warning("%s not found: marginality left empty (run 22c_elections.py)", f)
        return None
    return pd.read_csv(f, dtype={"datadotparl_id": str})


def run_shard(params: dict, paths: dict, k: int, *, sample: bool = False, force: bool = False) -> Path | None:
    year = shard_year(params, k)
    d = _dirs(paths)
    src = d["clean"] / f"entries_{year}.parquet"
    out = d["out"] / f"roles_{year}{'_sample' if sample else ''}.parquet"
    if out.exists() and not force:
        log.info("shard %d (%d): %s exists, skipping", k, year, out)
        return out
    if not src.exists():
        if sample:
            return None
        raise FileNotFoundError(f"{src} missing: run stage 20_clean for {year} first")
    idx = load_index(params, paths, sample=sample)
    e = pq.read_table(src, columns=["record_id", "date", "arena", "person_id", "datadotparl_id"]).to_pandas()
    e["datadotparl_id"] = e["datadotparl_id"].map(lambda x: str(x) if x else None)
    roles = pd.DataFrame([idx.assign(m, dt) for m, dt in zip(e["datadotparl_id"], e["date"])],
                         columns=OUT_COLS[5:])
    res = pd.concat([e.reset_index(drop=True), roles], axis=1)[OUT_COLS]
    buf = io.BytesIO()
    res.to_parquet(buf, index=False)
    atomic_write_bytes(out, buf.getvalue())
    log.info("shard %d (%d): %d entries; groups %s; roles found for %.1f%%", k, year, len(res),
             res["group"].value_counts().to_dict(), 100 * res["roles_found"].mean())
    _register(out, f"roles {year}: {len(res)} entries", sample)
    return out


def summary(params: dict, paths: dict, *, sample: bool = False) -> dict[str, Path]:
    """Counts by arena and group; government posts and whip flags; China entries by group and month."""
    from ..feasibility import keyword_pattern

    d = _dirs(paths)
    pat = keyword_pattern(params["feasibility"]["china_keywords"])
    parts = []
    for k in range(n_shards(params)):
        year = shard_year(params, k)
        rf = d["out"] / f"roles_{year}{'_sample' if sample else ''}.parquet"
        cf = d["clean"] / f"entries_{year}.parquet"
        if not rf.exists():
            if sample:
                continue
            raise FileNotFoundError(f"{rf} missing: run step 'shard' for {year} first")
        r = pd.read_parquet(rf)
        txt = pq.read_table(cf, columns=["record_id", "text"]).to_pandas()
        txt["china"] = txt["text"].map(lambda s: bool(pat.search(s or "")))
        parts.append(r.merge(txt[["record_id", "china"]], on="record_id", how="left"))
    df = pd.concat(parts, ignore_index=True)
    sfx = "_sample" if sample else ""
    out = {k: d["tables"] / f"{k}{sfx}.csv" for k in ("roles_summary", "roles_gov_posts", "roles_china_monthly_by_group")}

    rows = []
    for col in ("group", "group_ministers_only", "group_with_pps"):
        t = df.groupby(["arena", col]).size().unstack(fill_value=0)
        for a, row in t.iterrows():
            for g, n in row.items():
                rows.append({"coding": col, "arena": a, "group": g, "entries": int(n),
                             "china_entries": int(df[(df["arena"] == a) & (df[col] == g)]["china"].sum())})
    rows += [{"coding": "check", "arena": "all", "group": "roles_found_share", "entries": float(df["roles_found"].mean()), "china_entries": None},
             {"coding": "check", "arena": "all", "group": "isc_entries", "entries": int(df["isc"].sum()), "china_entries": int(df.loc[df["isc"], "china"].sum())},
             {"coding": "check", "arena": "all", "group": "pps_entries", "entries": int(df["pps"].sum()), "china_entries": int(df.loc[df["pps"], "china"].sum())}]
    atomic_write_bytes(out["roles_summary"], pd.DataFrame(rows).to_csv(index=False).encode("utf-8"))

    spells = pd.read_parquet(d["derived"] / f"spells{sfx}.parquet")
    gp = (spells[spells["kind"] == "government_post"].groupby(["name", "whip"])["datadotparl_id"]
          .nunique().rename("members").reset_index().sort_values(["whip", "members"], ascending=[False, False]))
    atomic_write_bytes(out["roles_gov_posts"], gp.to_csv(index=False).encode("utf-8"))

    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    cm = (df[df["china"]].groupby(["month", "group"]).size().unstack(fill_value=0)
          .reindex(columns=GROUPS, fill_value=0).reset_index())
    atomic_write_bytes(out["roles_china_monthly_by_group"], cm.to_csv(index=False).encode("utf-8"))
    log.info("summary written: %s", {k: str(v) for k, v in out.items()})
    return out
