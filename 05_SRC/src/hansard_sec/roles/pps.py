"""PPS spells for the robustness check: official GOV.UK snapshots + Wikipedia, combined and validated.

Sources
  * 14 official snapshots (04_Data/Codebook/pps_sources.csv): who was a PPS on one date.
  * Wikipedia biographies: spells extracted from infoboxes and sentences (by AI agents, each spell
    quoting its evidence and the article revision) -> 04_Data/Derived/pps/wiki_spells.jsonl.
  * Wikipedia ministry articles (Truss, Sunak, Starmer): PPS tables with dates -> ministry_rows.jsonl.
Combination rule (params roles.*): a spell starts on its stated start; a missing end is capped at the
earliest of the next change of Prime Minister, the next general election, or pps_max_months later.
Month precision -> first/last day of the month; year precision -> 1 Jan / 31 Dec. Undated spells are
kept in the evidence but not coded. A snapshot PPS with no covering spell adds a spell from the
snapshot date under the same cap.
  * Dated events (news, Hansard, official pages; quote-verified) -> spells, see pps_events.
Rule-capped ends are then cut at a later resignation, or the day before a later snapshot omitting the Member
(GOV.UK snapshots and published full lists of params roles.pps_full_list_min+ matched names).
Validation: for each snapshot, the share of its PPSs covered by a Wikipedia/ministry spell (recall),
and the share of Wikipedia/ministry spells covering that date whose MP the snapshot lists (agreement);
the same with event spells added (recall_with_events), flagging snapshots with a published list within 14 days.
"""
from __future__ import annotations

import calendar
import csv
import json
import logging
import re
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ..ingest.http import PoliteSession, atomic_write_bytes

log = logging.getLogger(__name__)
TITLES = r"(?:the|rt|hon|right|honourable|sir|dame|dr|mr|mrs|ms|miss|lord|lady|mp|qc|kc|cbe|obe|mbe|ld|lab|con|frsa)"


# --------------------------------------------------------------------------------------------- names
def norm_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^A-Za-z' -]", " ", s).lower().replace("'", "")
    toks = [t for t in re.split(r"[\s-]+", s) if t and not re.fullmatch(TITLES, t)]
    return " ".join(toks)


def surname(name: str) -> str:
    n = norm_name(name).split()
    return n[-1] if n else ""


# --------------------------------------------------------------------------------------------- snapshots
SEG = re.compile(r"\s+[–—-]\s+|•|;|,|\s+and\s+|\|")
NAME = re.compile(r"^\s*((?:(?:The\s+)?(?:Rt\.?\s+)?Hon\.?\s+|Sir\s+|Dame\s+|Dr\.?\s+|Mr\.?\s+|Mrs\.?\s+|Ms\.?\s+|Miss\s+)*"
                  r"[A-ZÀ-Þ][\w'’\.\-]+(?:\s+[A-ZÀ-Þ][\w'’\.\-]+){0,3})\s+MP\b")


def names_from_pdf(path: Path) -> list[str]:
    import pdfplumber

    out = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            prev = ""
            for line in (page.extract_text() or "").splitlines():
                for seg in SEG.split(line):
                    m = NAME.match(seg)
                    if not m:
                        continue
                    nm = m.group(1)
                    if len(nm.split()) == 1:  # surname only: the first name ended the previous line
                        tail = re.findall(r"([A-ZÀ-Þ][\w'’\.\-]+)\s*$", prev)
                        nm = (tail[0] + " " + nm) if tail else nm
                    out.append(nm)
                prev = line
    return out


def names_from_govuk_html(data: dict) -> list[str]:
    """The 2010 press release: table rows Department | Minister | PPS."""
    body = data["details"]["body"]
    names = []
    for row in re.findall(r"<tr>(.*?)</tr>", body, flags=re.S):
        cells = [re.sub(r"<[^>]+>", " ", c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.S)]
        if len(cells) >= 3 and cells[-1].strip() and "Private Secretary" not in cells[-1]:
            for part in re.split(r",| and |/", cells[-1]):
                if part.strip():
                    names.append(re.sub(r"\s+", " ", part).strip())
    return names


def fetch_sources(params: dict, root: Path, session: PoliteSession, out: Path) -> list[dict]:
    rows = list(csv.DictReader((root / params["roles"]["pps_sources"]).open()))
    got = []
    for r in rows:
        url = r["source_url"]
        if url.startswith("GOVUK_ATTACHMENT:"):
            c = session.get_json("https://www.gov.uk/api/content/" + url.split(":", 1)[1])
            url = next(a["url"] for a in c["details"]["attachments"] if a.get("content_type") == "application/pdf")
        f = out / (r["snapshot_date"] + ("_govuk.json" if r["format"] == "govuk_html" else ".pdf"))
        if not f.exists():
            resp = session.get(url)
            atomic_write_bytes(f, resp.content)
        got.append({**r, "resolved_url": url, "file": f})
    return got


# --------------------------------------------------------------------------------------------- matching
class Matcher:
    """Name -> datadotparl_id among Members who held a Commons seat on the date.

    Each Member is indexed under every known name (Members API display name, Wikidata label and
    aliases, e.g. maiden names). Strategies, in order, each kept only if exactly one candidate sat
    on the date: exact main name; exact (any known name); first + last name; known name ending with the printed name (split or
    surname-only fragments); surname + first-name prefix (Ed / Edward); close spelling (typos)."""

    def __init__(self, members: pd.DataFrame, bios: dict[str, dict]):
        self.bios = bios
        self.names: dict[str, set[str]] = {}
        for row in members.itertuples(index=False):
            ns = {getattr(row, "name_display", None), getattr(row, "name_wikidata", None)}
            ns |= set(str(getattr(row, "aliases", "") or "").split("|"))
            self.names[row.datadotparl_id] = {norm_name(n) for n in ns if isinstance(n, str) and n.strip()} - {""}
        # main names only (display name, Wikidata label): tried first, so an alias such as Jake Berry's
        # legal name "James Berry" does not make the Member called James Berry ambiguous
        self.primary: dict[str, set[str]] = {}
        for row in members.itertuples(index=False):
            for n in {getattr(row, "name_display", None), getattr(row, "name_wikidata", None)}:
                if isinstance(n, str) and norm_name(n):
                    self.primary.setdefault(norm_name(n), set()).add(row.datadotparl_id)
        self.by_norm: dict[str, set[str]] = {}
        for mid, ns in self.names.items():
            for n in ns:
                self.by_norm.setdefault(n, set()).add(mid)
                t = n.split()
                if len(t) > 2:
                    self.by_norm.setdefault(f"{t[0]} {t[-1]}", set()).add(mid)

    def sitting(self, mid: str, d: str) -> bool:
        v = (self.bios.get(mid) or {}).get("value") or {}
        return any((h.get("house") == 1) and h["startDate"][:10] <= d and (not h.get("endDate") or d <= h["endDate"][:10])
                   for h in v.get("houseMemberships") or [])

    def gov_post(self, mid: str, d: str) -> bool:
        v = (self.bios.get(mid) or {}).get("value") or {}
        return any(p["startDate"][:10] <= d and (not p.get("endDate") or d <= p["endDate"][:10])
                   for p in v.get("governmentPosts") or [])

    def _strategies(self, name: str):
        import difflib

        n = norm_name(name)
        if not n:
            return
        t = n.split()
        yield set(self.primary.get(n, set()))
        yield set(self.by_norm.get(n, set()))
        if len(t) > 2:
            yield set(self.by_norm.get(f"{t[0]} {t[-1]}", set()))
        yield {m for m, ns in self.names.items() if any(x.endswith(" " + n) for x in ns)}
        if len(t) >= 2:
            yield {m for m, ns in self.names.items() for x in ns
                   if x.split()[-1] == t[-1] and x.split()[0][:min(3, len(t[0]))] == t[0][:3]}
        close = set(difflib.get_close_matches(n, list(self.by_norm), n=5, cutoff=0.88))
        yield {m for c in close for m in self.by_norm[c]}

    def candidates(self, name: str) -> list[str]:
        """All candidates from the first strategy that finds any (used to decide which Biographies to fetch)."""
        for c in self._strategies(name):
            if c:
                return sorted(c)
        return []

    def match(self, name: str, d: str) -> tuple[str | None, str]:
        seen_any = False
        for c in self._strategies(name):
            if not c:
                continue
            seen_any = True
            live = [m for m in c if self.sitting(m, d)] if self.bios else list(c)
            if len(live) == 1:
                return live[0], "matched"
            if len(live) > 1:
                return None, "ambiguous"
        return None, ("not_sitting" if seen_any else "unmatched")


# --------------------------------------------------------------------------------------------- spells
def _bounds(s: str, end: bool) -> str | None:
    if not s:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    if re.fullmatch(r"\d{4}-\d{2}", s):
        y, m = map(int, s.split("-"))
        return f"{y:04d}-{m:02d}-{calendar.monthrange(y, m)[1] if end else 1:02d}"
    if re.fullmatch(r"\d{4}", s):
        return f"{s}-12-31" if end else f"{s}-01-01"
    return None


def cap_end(start: str, params: dict, next_snapshot: str | None = None, months: int | None | str = "default",
            elections: bool = True) -> str:
    """Earliest of: start + pps_max_months (unless months=None), the day before the next change of
    Prime Minister (or general election, if elections), and the day before the next snapshot (if given)."""
    r = params["roles"]
    months = int(r["pps_max_months"]) if months == "default" else months
    cand = []
    if months is not None:
        y, m, d = map(int, start.split("-"))
        mm = m - 1 + months
        yy, mm = y + mm // 12, mm % 12 + 1
        cand.append(date(yy, mm, min(d, calendar.monthrange(yy, mm)[1])))
    events = [e for e in r["prime_minister_changes"] + (r["general_elections"] if elections else []) if e > start]
    if next_snapshot:
        events.append(next_snapshot)
    cand += [date.fromisoformat(e) - timedelta(days=1) for e in events]
    return min(cand).isoformat() if cand else "9999-12-31"


def build(params: dict, members: pd.DataFrame, bios: dict, snapshots: list[dict],
          wiki: list[dict], ministry: list[dict], events: list[dict] | None = None
          ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (snapshot_matches, combined spells, validation, matched events).

    events: rows of 04_Data/Derived/pps/events.jsonl (news/Hansard/official pages; only quote-verified
    rows are used, see pps_events)."""
    from . import pps_events as pe
    mt = Matcher(members, bios)
    corpus_start, corpus_end = "2010-05-06", params["corpus"]["end"]
    # 1. snapshot names -> PPS ids (ministers dropped)
    snap_rows = []
    for s in snapshots:
        for nm in s["names"]:
            mid, status = mt.match(nm, s["snapshot_date"])
            if mid and mt.gov_post(mid, s["snapshot_date"]):
                status = "minister"
            snap_rows.append({"snapshot_date": s["snapshot_date"], "name_printed": nm, "datadotparl_id": mid, "status": status})
    snaps = pd.DataFrame(snap_rows).drop_duplicates(["snapshot_date", "name_printed"])
    pps_snap = snaps[snaps["status"] == "matched"].drop_duplicates(["snapshot_date", "datadotparl_id"])
    snap_dates = sorted(snaps["snapshot_date"].unique())

    # 2. Wikipedia + ministry spells
    spells = []
    for w in wiki:
        st, en = _bounds(w.get("start", ""), False), _bounds(w.get("end", ""), True)
        spells.append({"datadotparl_id": str(w["datadotparl_id"]), "start": st, "end": en,
                       "start_precision": w.get("start_precision", ""), "end_precision": w.get("end_precision", ""),
                       "source": "wikipedia_biography", "confidence": w.get("confidence", ""),
                       "evidence_ref": f"{w['article']} (rev {w['revid']})", "minister": w.get("minister", "")})
    for r in ministry:
        st = _bounds(r.get("start", ""), False)
        mid, status = mt.match(r["pps_name"], st or "2023-01-01")
        if mid is None:
            log.warning("ministry row not matched (%s): %s", status, r["pps_name"])
            continue
        spells.append({"datadotparl_id": mid, "start": st, "end": _bounds(r.get("end", ""), True),
                       "start_precision": "month" if st else "unknown", "end_precision": "month" if r.get("end") else "unknown",
                       "source": "wikipedia_ministry", "confidence": "high",
                       "evidence_ref": f"{r['ministry']} (rev {r['revid']})", "minister": r.get("minister", "")})
    sp = pd.DataFrame(spells)
    dated = sp[sp["start"].notna()].copy()
    nxt = {d: next((x for x in snap_dates if x > d), None) for d in dated["start"]}
    # Missing ends are capped by the full rule (12 months, change of Prime Minister, general election).
    # Ends known only to the year (-> 31 Dec) are capped at the next change of Prime Minister only:
    # the stated year is evidence the post outlived any election in between.
    year_end = dated["end"].notna() & dated["end"].str.endswith("-12-31") & (dated["end_precision"].isin(["year", "inferred", ""]))
    dated["end_rule"] = dated["end"].isna() | year_end
    dated["end"] = [cap_end(s, params) if (not isinstance(e, str)) else (min(e, cap_end(s, params, None, months=None, elections=False)) if y else e)
                    for s, e, y in zip(dated["start"], dated["end"], year_end)]
    dated = dated[(dated["end"] >= corpus_start) & (dated["start"] <= corpus_end)]

    # 2b. dated events (appointments, resignations, published lists) -> spells
    ev = pe.match_events(events or [], mt, _bounds)
    news = pe.events_to_spells(ev, params, cap_end)
    if not news.empty:
        news = news[(news["end"] >= corpus_start) & (news["start"] <= corpus_end)]
    recon = pd.concat([dated, news], ignore_index=True) if not news.empty else dated
    list_dates = sorted(ev.loc[ev["event"] == "listed", "date"].unique()) if not ev.empty else []

    # 3. validation against snapshots (before snapshot spells are added). Lists published within 14 days
    #    of a snapshot are flagged: they may copy it, so recall with events is not independent there.
    def cover(df, d):
        return set(df.loc[(df["start"] <= d) & (df["end"] >= d), "datadotparl_id"])

    val = []
    for d in snap_dates:
        listed = set(pps_snap.loc[pps_snap["snapshot_date"] == d, "datadotparl_id"])
        cov, cov2 = cover(dated, d), cover(recon, d)
        near = any(abs((date.fromisoformat(x) - date.fromisoformat(d)).days) <= 14 for x in list_dates)
        val.append({"snapshot_date": d, "snapshot_pps": len(listed), "covered_by_wikipedia": len(listed & cov),
                    "recall": round(len(listed & cov) / len(listed), 3) if listed else None,
                    "wikipedia_spells_on_date": len(cov), "agreement": round(len(cov & listed) / len(cov), 3) if cov else None,
                    "covered_with_events": len(listed & cov2),
                    "recall_with_events": round(len(listed & cov2) / len(listed), 3) if listed else None,
                    "agreement_with_events": round(len(cov2 & listed) / len(cov2), 3) if cov2 else None,
                    "event_list_within_14d": near,
                    "unmatched_names": int(((snaps["snapshot_date"] == d) & snaps["status"].isin(["unmatched", "ambiguous", "not_sitting"])).sum())})

    # 4. add snapshot spells where no Wikipedia/ministry spell covers the snapshot PPS
    add = []
    for r in pps_snap.itertuples(index=False):
        covered = ((recon["datadotparl_id"] == r.datadotparl_id) & (recon["start"] <= r.snapshot_date) & (recon["end"] >= r.snapshot_date)).any()
        if not covered:
            add.append({"datadotparl_id": r.datadotparl_id, "start": r.snapshot_date,
                        "end": cap_end(r.snapshot_date, params, next((x for x in snap_dates if x > r.snapshot_date), None)),
                        "start_precision": "snapshot", "end_precision": "rule", "source": "govuk_snapshot",
                        "confidence": "high", "evidence_ref": f"GOV.UK PPS list {r.snapshot_date}", "minister": "", "end_rule": True})
    combined = pd.concat([recon, pd.DataFrame(add)], ignore_index=True)
    # 5. rule-capped ends cut at a later resignation, or before a later snapshot that omits the Member
    #    (published full lists of 25+ matched names count as snapshots here; same-day lists are merged)
    listed_by = {d: set(pps_snap.loc[pps_snap["snapshot_date"] == d, "datadotparl_id"]) for d in snap_dates}
    if not ev.empty:
        full = ev[(ev["event"] == "listed") & (ev["status"] == "matched")].groupby(["source_url", "date"])["datadotparl_id"].apply(set)
        for (_, d), ids in full.items():
            if len(ids) >= int(params["roles"]["pps_full_list_min"]):
                listed_by[d] = listed_by.get(d, set()) | ids
    combined = pe.truncate_rule_ends(combined, ev, listed_by)
    combined = combined[combined["end"] >= combined["start"]].sort_values(["datadotparl_id", "start"])
    cols = ["datadotparl_id", "start", "end", "start_precision", "end_precision", "end_rule", "source", "confidence", "minister", "evidence_ref"]
    return snaps, combined[cols], pd.DataFrame(val), ev
