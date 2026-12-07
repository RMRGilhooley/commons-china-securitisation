"""Pre-registered events (Appendix A), compared descriptively with the Bai-Perron break dates.

Input   config/events.csv (written by the author): date, event, origin, expected_zB, expected_zA, source
        [, url, rationale]; dates YYYY-MM-DD or DD/MM/YYYY (day first)
Output  06_Outputs/Tables/events.csv, the validated copy that Quarto reads

origin is one of params timeseries.event_origins (the actor who took the dated decision);
expected_zB / expected_zA are "+", "-" or "0" (z_B higher = more securitising; z_A higher = more
favourable). A break coincides with an event if the event date lies in the break date's 95%
confidence interval (timeseries.event_match: break_ci95); nothing is tested.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pandas as pd

from ..config import ROOT

COLUMNS = ["date", "event", "origin", "expected_zB", "expected_zA", "source"]
OPTIONAL = ["url", "rationale"]          # may follow the required columns, in this order
DIRECTIONS = {"+", "-", "0"}
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
_DMY = re.compile(r"(\d{2})/(\d{2})/(\d{4})")   # UK day-first, e.g. 09/11/2010 = 9 November 2010


def _iso_date(s: str) -> str:
    """YYYY-MM-DD or DD/MM/YYYY -> YYYY-MM-DD; ValueError if neither or not a real date."""
    if _ISO.fullmatch(s):
        iso = s
    elif m := _DMY.fullmatch(s):
        iso = f"{m[3]}-{m[2]}-{m[1]}"
    else:
        raise ValueError
    date.fromisoformat(iso)              # rejects 31/02 etc.
    return iso


def load_events(params: dict, path: Path | None = None) -> pd.DataFrame:
    """Read and check the author's event list; raises ValueError naming every problem found.
    Dates may be written YYYY-MM-DD or DD/MM/YYYY and are returned as YYYY-MM-DD."""
    f = path or ROOT / params["timeseries"]["events"]
    ev = pd.read_csv(f, dtype=str, keep_default_na=False)
    cols = list(ev.columns)
    if cols[:len(COLUMNS)] != COLUMNS or cols[len(COLUMNS):] != OPTIONAL[:len(cols) - len(COLUMNS)]:
        raise ValueError(f"{f}: columns must be {COLUMNS} (optionally followed by {OPTIONAL}), found {cols}")
    start, end = params["corpus"]["start"], params["corpus"]["end"]
    origins = set(params["timeseries"]["event_origins"])
    problems = []
    for i, r in ev.iterrows():
        line = i + 2
        try:
            d = _iso_date(r["date"])
            ev.at[i, "date"] = d
            if not (str(start) <= d <= str(end)):
                problems.append(f"line {line}: date {d} outside {start} to {end}")
        except ValueError:
            problems.append(f"line {line}: date must be YYYY-MM-DD or DD/MM/YYYY, found {r['date']!r}")
        if not r["event"].strip():
            problems.append(f"line {line}: event is empty")
        if r["origin"] not in origins:
            problems.append(f"line {line}: origin must be one of {sorted(origins)}, found {r['origin']!r}")
        for c in ("expected_zB", "expected_zA"):
            if r[c] not in DIRECTIONS:
                problems.append(f"line {line}: {c} must be +, - or 0, found {r[c]!r}")
        if not r["source"].strip():
            problems.append(f"line {line}: source is empty")
    if ev[["date", "event"]].duplicated().any():
        problems.append("duplicate rows (same date and event)")
    if problems:
        raise ValueError(f"{f}:\n  " + "\n  ".join(problems))
    return ev.sort_values("date").reset_index(drop=True)


def export(params: dict, paths: dict) -> Path:
    """Validate the event list and write the copy Quarto reads."""
    ev = load_events(params)
    out = paths["outputs"] / "Tables" / "events.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out, index=False)
    return out
