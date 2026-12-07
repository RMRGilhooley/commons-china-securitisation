"""Dated PPS events from news, Hansard and official pages (robustness coding only).

Input   04_Data/Derived/pps/events_raw/*.jsonl   rows collected by AI research agents, each quoting its source
Output  04_Data/Derived/pps/events.jsonl         the same rows plus a quote check (verified / not_found / fetch_failed)

Every row names one MP, an event (appointed, resigned, sacked, left_post, listed, serving), a date and the
source URL with a verbatim quote. verify() re-downloads each source and checks that the quote appears in
the page text; only verified rows are coded. Pages are cached under raw/pps_news/ by URL hash.

events_to_spells() turns verified events into spells, per Member in date order:
  * appointed / listed / serving open a spell or extend the last observation of an open one;
  * resigned / sacked / left_post close the open spell on that date; with no open spell they add a
    spell back to the later of 12 months earlier and the last change of Prime Minister or general election;
  * an open spell's end is capped by the same rule as everywhere else (cap_end) from its last observation;
    an observation after that cap starts a new spell.
truncate_rule_ends() then cuts any spell whose end came from the cap rule at the first later end event
for that Member, or the day before the first later full list (GOV.UK snapshot, or a published list of
roles.pps_full_list_min+ names) that does not include them.
"""
from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ..ingest.http import BlockedError, FetchError, PoliteSession, atomic_write_bytes

log = logging.getLogger(__name__)
START, END, POINT = {"appointed"}, {"resigned", "sacked", "left_post"}, {"listed", "serving"}


# --------------------------------------------------------------------------------------------- quote check
def _text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    return norm_text(html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw)))


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                   "–": "-", "—": "-", " ": " "}))
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_found(quote: str, page: str) -> bool:
    """True if every fragment of the quote (split at ellipses) of 4+ words appears in the page text."""
    frags = [f.strip(" .,;:'\"") for f in re.split(r"\.\.\.|…|\[\.\.\.\]", norm_text(quote))]
    frags = [f for f in frags if len(f.split()) >= 4] or [norm_text(quote)]
    return all(f in page for f in frags)


def fetch_page(session: PoliteSession, url: str, cache: Path) -> str | None:
    f = cache / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".html")
    if f.exists():
        return f.read_text(errors="replace")
    try:
        r = session.get(url)
    except (FetchError, BlockedError) as e:
        log.info("fetch failed: %s (%s)", url, str(e)[:80])
        return None
    atomic_write_bytes(f, r.content)
    return r.text


def verify(rows: list[dict], session: PoliteSession, cache: Path) -> list[dict]:
    pages: dict[str, str | None] = {}
    out = []
    for r in rows:
        u = r.get("source_url", "")
        if u not in pages:
            raw = fetch_page(session, u, cache) if u.startswith("http") else None
            pages[u] = _text(raw) if raw is not None else None
        p = pages[u]
        status = "fetch_failed" if p is None else ("verified" if quote_found(r.get("quote", ""), p) else "not_found")
        out.append({**r, "quote_check": status})
    return out


# --------------------------------------------------------------------------------------------- spells
def match_events(rows: list[dict], mt, bounds) -> pd.DataFrame:
    """Verified rows -> one row per (Member, event, date). bounds is pps._bounds."""
    out = []
    for r in rows:
        if r.get("quote_check") != "verified" or r.get("event") not in START | END | POINT:
            continue
        d = r.get("event_date", "")
        st = bounds(d, False)
        if not st:
            continue
        when = bounds(d, True) if r["event"] in END else st
        mid, status = mt.match(r["name_as_printed"], st)
        if mid and r["event"] in POINT and mt.gov_post(mid, st):
            status = "minister"
        out.append({"datadotparl_id": mid, "status": status, "event": r["event"], "date": when,
                    "precision": "day" if len(d) == 10 else "month", "source_url": r["source_url"],
                    "name_as_printed": r["name_as_printed"]})
    return pd.DataFrame(out, columns=["datadotparl_id", "status", "event", "date", "precision", "source_url", "name_as_printed"])


def _back(d: str, params: dict) -> str:
    r = params["roles"]
    y, m, dd = map(int, d.split("-"))
    k = y * 12 + (m - 1) - int(r["pps_max_months"])
    floor = [date(k // 12, k % 12 + 1, min(dd, 28)).isoformat()]   # pps_max_months earlier
    floor += [e for e in r["prime_minister_changes"] + r["general_elections"] if e <= d]
    return max(floor)


def events_to_spells(ev: pd.DataFrame, params: dict, cap_end) -> pd.DataFrame:
    rows = []
    ok = ev[ev["status"] == "matched"].sort_values(["datadotparl_id", "date"])
    for mid, g in ok.groupby("datadotparl_id"):
        start = last = None
        refs: list[str] = []

        def close(end: str, rule: bool):
            rows.append({"datadotparl_id": mid, "start": start, "end": end, "start_precision": "event",
                         "end_precision": "rule" if rule else "event", "end_rule": rule, "source": "news_event",
                         "confidence": "medium", "minister": "", "evidence_ref": " | ".join(dict.fromkeys(refs))})

        for e in g.itertuples(index=False):
            if e.event in END:
                if start is None:
                    start, refs = _back(e.date, params), []
                refs.append(e.source_url)
                close(e.date, False)
                start = last = None
                continue
            if start is not None and e.date > cap_end(last, params):
                close(cap_end(last, params), True)
                start = None
            if start is None:
                start, refs = e.date, []
            last = e.date
            refs.append(e.source_url)
        if start is not None:
            close(cap_end(last, params), True)
    return pd.DataFrame(rows)


def truncate_rule_ends(sp: pd.DataFrame, ev: pd.DataFrame, listed: dict[str, set[str]]) -> pd.DataFrame:
    """Cut rule-capped ends at a later end event, or the day before a later snapshot omitting the Member."""
    ends = ev[(ev["status"] == "matched") & ev["event"].isin(END)].groupby("datadotparl_id")["date"].apply(sorted).to_dict()
    snaps = sorted(listed)
    sp = sp.copy()
    new_end = []
    for r in sp.itertuples(index=False):
        e = r.end
        if bool(r.end_rule):
            e = min([e] + [x for x in ends.get(r.datadotparl_id, []) if r.start <= x < e])
            miss = [s for s in snaps if r.start < s <= e and r.datadotparl_id not in listed[s]]
            if miss:
                e = min(e, (date.fromisoformat(miss[0]) - timedelta(days=1)).isoformat())
        new_end.append(e)
    sp["end"] = new_end
    return sp


def load_raw(der: Path) -> list[dict]:
    rows = []
    for f in sorted((der / "events_raw").glob("*.jsonl")):
        for i, line in enumerate(f.open(encoding="utf-8")):
            if line.strip():
                r = json.loads(line)
                r["collected_in"] = f"{f.name}:{i + 1}"
                rows.append(r)
    return rows
