"""Feasibility counts: how often MPs speak about China, from keyword counts alone.

Run before pre-registration to set realistic sparsity for the power simulations (Appendix G) and to
decide the time unit and reference-group rules. It reads only who spoke, when and whether the entry
mentions China; it computes no stance score and uses no embedding.

Input   interim/clean/entries_<year>.parquet           (stage 20_clean)
Output  derived/feasibility/china_mp_month.parquet     (MP x sitting month counts; registered)
        06_Outputs/Tables/feasibility_monthly.csv      (one row per sitting month)
        06_Outputs/Tables/feasibility_quarterly.csv    (one row per calendar quarter with sittings)
        06_Outputs/Tables/feasibility_summary.csv      (key figures)

A sitting month is a calendar month with at least one chamber sitting. Committee evidence given in
other months is counted in the summary but not in the monthly tables.
"""
from __future__ import annotations

import io
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .. import manifest
from ..ingest.http import atomic_write_bytes
from ..ingest.pipeline import n_shards, shard_year

log = logging.getLogger(__name__)
PRODUCER = "05_SRC/scripts/27_feasibility.py"
ARENAS = ["chamber", "westminster_hall", "committee_evidence"]


def keyword_pattern(keywords: list[str]) -> re.Pattern:
    """Case-sensitive whole-word match; straight and curly apostrophes are treated alike."""
    alts = sorted((re.escape(k).replace("'", "['’]") for k in keywords), key=len, reverse=True)
    return re.compile(r"(?<![\w-])(?:" + "|".join(alts) + r")(?![\w-])")


def count_year(path: Path, pattern: re.Pattern) -> pd.DataFrame:
    """Per (person, date, arena): number of entries and number mentioning China."""
    t = pq.read_table(path, columns=["person_id", "date", "arena", "text"]).to_pandas()
    t = t[t["person_id"].notna()]
    t["china"] = t["text"].map(lambda s: bool(pattern.search(s or "")))
    return (t.groupby(["person_id", "date", "arena"], as_index=False)
            .agg(n_entries=("china", "size"), n_china=("china", "sum")))


def pool_sizes(active: pd.DataFrame, eta: int = 1) -> pd.Series:
    """For each period t: MPs active in t - eta, t and t + eta (NaN at the ends).

    `active` is a boolean frame, rows = consecutive periods, columns = MPs.
    """
    a = active.to_numpy()
    out = np.full(a.shape[0], np.nan)
    for t in range(eta, a.shape[0] - eta):
        out[t] = (a[t - eta] & a[t] & a[t + eta]).sum()
    return pd.Series(out, index=active.index)


def _period_table(df: pd.DataFrame, period: str, min_pool: int) -> pd.DataFrame:
    china = df[df["n_china"] > 0]
    tab = pd.DataFrame({
        "n_entries": df.groupby(period)["n_entries"].sum(),
        "n_speakers": df.groupby(period)["person_id"].nunique(),
        "n_china_entries": df.groupby(period)["n_china"].sum(),
        "n_china_speakers": china.groupby(period)["person_id"].nunique(),
    }).fillna(0)
    for a in ARENAS:
        tab[f"china_{a}"] = df[df["arena"] == a].groupby(period)["n_china"].sum()
    tab = tab.fillna(0)
    active = (china.assign(v=True).pivot_table(index=period, columns="person_id", values="v",
                                               aggfunc="any", fill_value=False)
              .reindex(tab.index, fill_value=False).astype(bool))
    tab["pool_eta1"] = pool_sizes(active, 1)
    tab["pool_ok"] = tab["pool_eta1"] >= min_pool
    tab["participation"] = tab["n_china_speakers"] / tab["n_speakers"]
    return tab.reset_index()


def _summary(monthly: pd.DataFrame, quarterly: pd.DataFrame, mp: pd.DataFrame,
             off_month_evidence: int, min_pool: int) -> pd.DataFrame:
    def q(s, p):
        return float(np.nanpercentile(s, p))

    m, qt = monthly, quarterly
    per_mp = mp.groupby("person_id").agg(months=("sitting_month", "nunique"),
                                         china_months=("n_china", lambda s: (s > 0).sum()))
    per_mp["share"] = per_mp["china_months"] / per_mp["months"]
    rows = [
        ("sitting_months", len(m)),
        ("quarters_with_sittings", len(qt)),
        ("china_entries_total", int(m["n_china_entries"].sum())),
        ("china_share_of_entries", m["n_china_entries"].sum() / m["n_entries"].sum()),
        ("china_entries_per_month_mean", m["n_china_entries"].mean()),
        ("china_entries_per_month_median", m["n_china_entries"].median()),
        ("china_entries_per_month_p10", q(m["n_china_entries"], 10)),
        ("china_entries_per_month_min", m["n_china_entries"].min()),
        ("china_evidence_entries_per_month_median", m["china_committee_evidence"].median()),
        ("months_with_lt3_china_evidence_entries_share", (m["china_committee_evidence"] < 3).mean()),
        ("china_evidence_entries_outside_sitting_months", off_month_evidence),
        ("china_speakers_per_month_mean", m["n_china_speakers"].mean()),
        ("china_speakers_per_month_median", m["n_china_speakers"].median()),
        ("china_speakers_per_month_p10", q(m["n_china_speakers"], 10)),
        ("participation_per_month_mean", m["participation"].mean()),
        ("participation_per_month_median", m["participation"].median()),
        ("mps_who_spoke", len(per_mp)),
        ("mps_ever_on_china", int((per_mp["china_months"] > 0).sum())),
        ("mp_china_month_share_mean", per_mp["share"].mean()),
        ("mp_china_month_share_median", per_mp["share"].median()),
        ("mp_china_month_share_p90", q(per_mp["share"], 90)),
        ("mps_share_ge_0.10", int((per_mp["share"] >= 0.10).sum())),
        ("mps_share_ge_0.20", int((per_mp["share"] >= 0.20).sum())),
        ("mps_share_ge_0.35", int((per_mp["share"] >= 0.35).sum())),
        ("leadscore_min_pool", min_pool),
        ("monthly_pool_eta1_median", m["pool_eta1"].median()),
        ("monthly_pool_eta1_p10", q(m["pool_eta1"], 10)),
        ("monthly_share_of_months_pool_ok", m.loc[m["pool_eta1"].notna(), "pool_ok"].mean()),
        ("monthly_eligible_mp_months_approx", int(m.loc[m["pool_ok"], "n_china_speakers"].sum())),
        ("quarterly_pool_eta1_median", qt["pool_eta1"].median()),
        ("quarterly_share_of_quarters_pool_ok", qt.loc[qt["pool_eta1"].notna(), "pool_ok"].mean()),
        ("quarterly_eligible_mp_quarters_approx", int(qt.loc[qt["pool_ok"], "n_china_speakers"].sum())),
    ]
    return pd.DataFrame(rows, columns=["measure", "value"])


def run(params: dict, paths: dict, *, sample: bool = False) -> dict[str, Path]:
    pattern = keyword_pattern(params["feasibility"]["china_keywords"])
    min_pool = 3 * int(params["leadscore"]["min_group_size"])
    src = Path(paths["interim"]) / "clean"
    parts = []
    for k in range(n_shards(params)):
        f = src / f"entries_{shard_year(params, k)}.parquet"
        if not f.exists():
            if sample:
                continue
            raise FileNotFoundError(f"{f} missing: run stage 20_clean first")
        parts.append(count_year(f, pattern))
        log.info("counted %s", f.name)
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M")
    sitting = set(df.loc[df["arena"] == "chamber", "month"])
    off = int(df.loc[~df["month"].isin(sitting), "n_china"].sum())
    df = df[df["month"].isin(sitting)].copy()
    order = sorted(sitting)
    df["sitting_month"] = df["month"].map({m: i for i, m in enumerate(order)})
    df["quarter"] = df["date"].dt.to_period("Q")

    monthly = _period_table(df, "month", min_pool)
    monthly["month"] = monthly["month"].astype(str)
    quarterly = _period_table(df, "quarter", min_pool)
    quarterly["quarter"] = quarterly["quarter"].astype(str)
    mp = (df.groupby(["person_id", "sitting_month"], as_index=False)
          .agg(n_entries=("n_entries", "sum"), n_china=("n_china", "sum")))
    summary = _summary(monthly, quarterly, mp, off, min_pool)

    tables = Path(paths["outputs"]) / "Tables"
    derived = Path(paths["derived"]) / "feasibility"
    suffix = "_sample" if sample else ""
    out = {
        "monthly": tables / f"feasibility_monthly{suffix}.csv",
        "quarterly": tables / f"feasibility_quarterly{suffix}.csv",
        "summary": tables / f"feasibility_summary{suffix}.csv",
        "mp_month": derived / f"china_mp_month{suffix}.parquet",
    }
    for key in ("monthly", "quarterly", "summary"):
        frame = {"monthly": monthly, "quarterly": quarterly, "summary": summary}[key]
        atomic_write_bytes(out[key], frame.to_csv(index=False).encode("utf-8"))
    buf = io.BytesIO()
    mp.to_parquet(buf, index=False)
    atomic_write_bytes(out["mp_month"], buf.getvalue())
    if not sample:
        manifest.register(out["mp_month"], PRODUCER, f"China keyword counts per MP and sitting month: {len(mp)} rows")
    log.info("summary:\n%s", summary.to_string(index=False))
    return out
