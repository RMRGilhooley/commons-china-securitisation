"""Evidence for PPS spells (robustness only) and dates of birth, from Wikidata and Wikipedia.

No dated official source of Parliamentary Private Secretaries exists. This module gathers evidence:
  1. every Member of the Commons between two dates (Members API search);
  2. their English Wikipedia article and date of birth (Wikidata, property P10428 = parliament.uk ID;
     wikidata_dob/choose_dob keep the precision of each date and resolve conflicting statements);
  3. each article's wikitext (with revision ID, for provenance), from which infobox offices and
     sentences that mention a PPS role are extracted.
Turning the sentences into dated spells is done separately and validated against the official
GOV.UK snapshots (04_Data/Codebook/pps_sources.csv). Wikipedia text is CC BY-SA; only short excerpts
are kept, with the article title and revision ID.
"""
from __future__ import annotations

import html
import re

import pandas as pd

from ..ingest.http import PoliteSession

SEARCH = "https://members-api.parliament.uk/api/Members/Search"
SPARQL = "https://query.wikidata.org/sparql"
WP_API = "https://en.wikipedia.org/w/api.php"
PPS_RE = re.compile(r"(?i)parliamentary private secretar|\bPPS\b")


def commons_members(session: PoliteSession, start: str, end: str) -> pd.DataFrame:
    rows, skip = [], 0
    while True:
        d = session.get_json(SEARCH, params={
            "House": 1, "MembershipInDateRange.WasMemberOnOrAfter": start,
            "MembershipInDateRange.WasMemberOnOrBefore": end, "skip": skip, "take": 20})
        for it in d["items"]:
            v = it["value"]
            rows.append({"datadotparl_id": str(v["id"]), "name_display": v["nameDisplayAs"],
                         "name_list": v["nameListAs"], "gender": v.get("gender")})
        skip += 20
        if skip >= d["totalResults"]:
            return pd.DataFrame(rows).drop_duplicates("datadotparl_id")


def wikidata_links(session: PoliteSession, ids: list[str], batch: int = 300) -> pd.DataFrame:
    rows = []
    for i in range(0, len(ids), batch):
        values = " ".join(f'"{x}"' for x in ids[i:i + batch])
        q = ("SELECT ?id ?item ?article ?dob ?label (GROUP_CONCAT(DISTINCT ?alt; separator='|') AS ?alts) WHERE { "
             "VALUES ?id { " + values + " } ?item wdt:P10428 ?id . "
             "OPTIONAL { ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> . } "
             "OPTIONAL { ?item wdt:P569 ?dob } OPTIONAL { ?item rdfs:label ?label FILTER(LANG(?label) = 'en') } "
             "OPTIONAL { ?item skos:altLabel ?alt FILTER(LANG(?alt) = 'en') } } GROUP BY ?id ?item ?article ?dob ?label")
        resp = session.get(SPARQL, params={"query": q, "format": "json"})
        for b in resp.json()["results"]["bindings"]:
            rows.append({"datadotparl_id": b["id"]["value"], "wikidata": b["item"]["value"].rsplit("/", 1)[-1],
                         "article": b.get("article", {}).get("value"),
                         "dob": b.get("dob", {}).get("value", "")[:10] or None,
                         "name_wikidata": b.get("label", {}).get("value"), "aliases": b.get("alts", {}).get("value", "")})
    df = pd.DataFrame(rows)
    # an item can carry several birth dates; keep the first, and flag the conflict
    agg = df.groupby("datadotparl_id").agg(wikidata=("wikidata", "first"), article=("article", "first"),
                                           dob=("dob", "first"), n_dob=("dob", "nunique"),
                                           name_wikidata=("name_wikidata", "first"), aliases=("aliases", "first")).reset_index()
    return agg


PARLIAMENTS_2010_2025 = ["Q35494253", "Q30524718", "Q30524710", "Q77685926", "Q126063447"]  # 55th-59th


def wikidata_commons_ids(session: PoliteSession) -> set[str]:
    """parliament.uk IDs of everyone Wikidata records as a member of the 55th-59th Parliaments.

    The Members API search filters on a Member's *current* house, so it misses former MPs now in the
    Lords; this list fills that gap."""
    q = ("SELECT DISTINCT ?id WHERE { VALUES ?pos { " + " ".join(f"wd:{x}" for x in PARLIAMENTS_2010_2025) +
         " } ?item p:P39/ps:P39 ?pos ; wdt:P10428 ?id . }")
    resp = session.get(SPARQL, params={"query": q, "format": "json"})
    return {b["id"]["value"] for b in resp.json()["results"]["bindings"]}


def fetch_wikitext(session: PoliteSession, titles: list[str], batch: int = 50) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(titles), batch):
        d = session.get_json(WP_API, params={
            "action": "query", "prop": "revisions", "rvprop": "ids|content", "rvslots": "main",
            "titles": "|".join(titles[i:i + batch]), "redirects": 1, "format": "json", "formatversion": 2})
        q = d["query"]
        back = {r["to"]: r["from"] for r in q.get("redirects", [])}
        back.update({n["to"]: n["from"] for n in q.get("normalized", [])})
        for p in q["pages"]:
            if "revisions" not in p:
                continue
            rev = p["revisions"][0]
            src = back.get(p["title"], p["title"])
            src = back.get(src, src)
            out[src] = {"title": p["title"], "revid": rev["revid"], "wikitext": rev["slots"]["main"]["content"]}
    return out


def _plain(s: str) -> str:
    s = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", s, flags=re.S)
    s = re.sub(r"\{\{(?:[^{}]|\{\{[^{}]*\}\})*\}\}", "", s)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"'{2,}", "", s)
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def extract_evidence(wikitext: str) -> dict:
    """Infobox offices mentioning a PPS role (with raw term dates) and plain-text sentences that do."""
    infobox = []
    for m in re.finditer(r"\|\s*office(\d*)\s*=\s*([^\n]*)", wikitext):
        if not PPS_RE.search(m.group(2)):
            continue
        k = m.group(1)
        def field(name):
            f = re.search(r"\|\s*" + name + k + r"\s*=\s*([^\n]*)", wikitext)
            return _plain(f.group(1)) if f else ""
        infobox.append({"office": _plain(m.group(2)), "term_start": field("term_start"),
                        "term_end": field("term_end"), "minister": field("primeminister") or field("minister")})
    body = re.sub(r"\{\{\s*Infobox.*?\n\}\}", "", wikitext, flags=re.S | re.I)
    text = _plain(body)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if PPS_RE.search(s)]
    return {"infobox": infobox, "sentences": sentences[:25]}


def section_wikitext(session: PoliteSession, page: str, heading_re: str = r"(?i)private secretar") -> dict | None:
    d = session.get_json(WP_API, params={"action": "parse", "page": page, "prop": "sections|revid",
                                         "redirects": 1, "format": "json"})["parse"]
    idx = next((s["index"] for s in d["sections"] if re.search(heading_re, s["line"])), None)
    if idx is None:
        return None
    w = session.get_json(WP_API, params={"action": "parse", "page": page, "prop": "wikitext", "section": idx,
                                         "redirects": 1, "format": "json"})["parse"]
    return {"page": d["title"], "revid": d["revid"], "wikitext": w["wikitext"]["*"]}


# --------------------------------------------------------------------------------------------- dates of birth
PRECISION = {9: "year", 10: "month", 11: "day"}


def wikidata_dob(session: PoliteSession, qids: list[str], batch: int = 300) -> pd.DataFrame:
    """Every P569 statement of each item, with its precision (9 year, 10 month, 11 day) and rank."""
    rows = []
    for i in range(0, len(qids), batch):
        q = ("SELECT ?item ?dob ?prec ?rank WHERE { VALUES ?item { " + " ".join(f"wd:{x}" for x in qids[i:i + batch]) +
             " } ?item p:P569 ?st . ?st psv:P569 ?v ; wikibase:rank ?rank . "
             "?v wikibase:timeValue ?dob ; wikibase:timePrecision ?prec . }")
        resp = session.get(SPARQL, params={"query": q, "format": "json"})
        for b in resp.json()["results"]["bindings"]:
            rows.append({"wikidata": b["item"]["value"].rsplit("/", 1)[-1], "dob": b["dob"]["value"][:10],
                         "prec": int(b["prec"]["value"]), "rank": b["rank"]["value"].rsplit("#", 1)[-1]})
    return pd.DataFrame(rows, columns=["wikidata", "dob", "prec", "rank"])


def _point(dob: str, prec: int) -> str:
    """A year-only date -> 1 July; a month-only date -> the 15th (the middle of the interval)."""
    return dob[:4] + "-07-01" if prec == 9 else dob[:7] + "-15" if prec == 10 else dob[:10]


def choose_dob(st: pd.DataFrame) -> dict | None:
    """One date of birth from an item's statements: drop deprecated; prefer preferred rank, then the most
    precise value. Two year-only values a year apart (typically estimated from a stated age) -> the
    boundary between them (1 January of the later year), precision 'year_pair'. Otherwise the earliest
    of the most precise values, flagged as a conflict if they differ."""
    st = st[(st["rank"] != "DeprecatedRank") & (st["prec"] >= 9)]
    if st.empty:
        return None
    if (st["rank"] == "PreferredRank").any():
        st = st[st["rank"] == "PreferredRank"]
    st = st[st["prec"] == st["prec"].max()]
    vals = sorted(set(st["dob"]))
    prec = int(st["prec"].iloc[0])
    if len(vals) == 1:
        return {"dob_point": _point(vals[0], prec), "precision": PRECISION[prec], "n_values": 1, "conflict": False}
    years = sorted({int(v[:4]) for v in vals})
    if prec == 9 and len(years) == 2 and years[1] - years[0] == 1:
        return {"dob_point": f"{years[1]}-01-01", "precision": "year_pair", "n_values": len(vals), "conflict": False}
    return {"dob_point": _point(vals[0], prec), "precision": PRECISION[prec], "n_values": len(vals), "conflict": True}
