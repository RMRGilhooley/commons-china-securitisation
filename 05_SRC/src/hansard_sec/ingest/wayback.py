"""FAC/Defence oral evidence before the Committees API era (May 2010 - Oct/Dec 2013), from Internet
Archive snapshots of publications.parliament.uk (fetched from web.archive.org only).

prepare  build_inventory(): CDX index -> candidate documents -> one entry per evidence session with
         a primary source (best available version) and, where it exists, an alternate of the other
         correction status (for the corrected-vs-uncorrected comparison). Snapshots are pinned by
         timestamp, so a rerun fetches the same bytes.
shard    session_documents(): download the pinned pages of one session; parse_candidate(): bytes ->
         paragraphs + info, via legacy.py.

Preference among versions of one session: dated corrected pages (as printed with the report) >
corrected transcript folder (c...) > corrected evidence in the report PDF > uncorrected folder (uc...).
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict

from . import legacy
from .http import PoliteSession

log = logging.getLogger(__name__)

HOST_RE = re.compile(r"^https?://(?:www\.)?publications\.parliament\.uk(?::80)?", re.IGNORECASE)
_DATED = re.compile(r"/pa/(cm\d{6})/cmselect/(\w+)/(\d+)/(\d{6})(\d\d)\.htm$")
# File names repeat the folder's prefix and HC number, then an optional 2-digit page:
# uc1552-i/uc155201.htm (page 1), uc267-i/uc267.htm (bare). The back-reference stops "uc267.htm"
# being read as HC 2, page 67.
_FOLDER = re.compile(r"/pa/(cm\d{6})/cmselect/(\w+)/((u?c)(\d+)-([ivxl]+))/\4\5(\d\d)?\.htm$", re.IGNORECASE)
_REPORT_PAGE = re.compile(r"/pa/(cm\d{6})/cmselect/(\w+)/(\d+)/\3(\d\d)\.htm$")
_REPORT_PDF = re.compile(r"/pa/(cm\d{6})/cmselect/(\w+)/(\d+)/\3\.pdf$")
_QRANGE = re.compile(r"Question(?:s| Numbers:?)\s*\[?(\d+)", re.IGNORECASE)
RANK = {"dated": 0, "folder_c": 1, "report": 2, "folder_uc": 3}


def snapshot_url(spec: dict, ts: str, url: str) -> str:
    return spec["snapshot_url"].format(ts=ts, url=url)


def cdx_lines(session: PoliteSession, spec: dict, sess: str, com: str) -> str:
    resp = session.get(spec["cdx_url"], params={
        "url": f"{spec['host']}/pa/{sess}/cmselect/{com}/", "matchType": "prefix",
        "fl": "original,timestamp,statuscode,mimetype", "filter": "statuscode:200",
        "collapse": "urlkey", "limit": "100000"})
    return resp.text


def parse_cdx(text: str) -> dict[str, tuple[str, str]]:
    """path (host stripped) -> (original url, timestamp); one capture per URL (the earliest 200)."""
    caps = {}
    for line in text.splitlines():
        p = line.split()
        if len(p) >= 3 and p[2] == "200":
            caps.setdefault(HOST_RE.sub("", p[0]), (p[0], p[1]))
    return caps


def candidates_from_cdx(caps: dict[str, tuple[str, str]]) -> dict[str, list[dict]]:
    """Group captured URLs into candidate documents (no fetching)."""
    dated: dict[tuple, dict[int, str]] = defaultdict(dict)
    folders: dict[tuple, dict[int, str]] = defaultdict(dict)
    report_pages: dict[tuple, dict[int, str]] = defaultdict(dict)
    pdfs = {}
    for path in caps:
        if m := _DATED.search(path):
            dated[(m[1], m[2], m[3], m[4])][int(m[5])] = path
        elif m := _FOLDER.search(path):
            folders[(m[1], m[2], m[3].lower(), m[4].lower(), m[5])][int(m[7] or 0)] = path
        elif m := _REPORT_PAGE.search(path):
            report_pages[(m[1], m[2], m[3])][int(m[4])] = path
        elif m := _REPORT_PDF.search(path):
            pdfs[(m[1], m[2], m[3])] = path
    out = {"dated": [], "folder": [], "report": []}
    for (sess, com, hc, yymmdd), pages in dated.items():
        if 1 in pages:
            out["dated"].append({"kind": "dated", "session": sess, "committee": com, "hc": hc,
                                 "yymmdd": yymmdd, "index": pages[1],
                                 "pages": {n: p for n, p in sorted(pages.items()) if n != 1}})
    for (sess, com, d, cu, hc), pages in folders.items():
        numbered = {n: p for n, p in pages.items() if n > 0}
        use = numbered or pages                      # the bare file only when nothing is numbered
        out["folder"].append({"kind": "folder_" + cu, "session": sess, "committee": com, "dir": d, "hc": hc,
                              "pages": [p for _, p in sorted(use.items())]})
    for key, pages in report_pages.items():
        out["report"].append({"kind": "report", "session": key[0], "committee": key[1], "hc": key[2],
                              "pages": {n: p for n, p in sorted(pages.items())}, "pdf": pdfs.get(key)})
    return out


def _fetch(session: PoliteSession, spec: dict, caps: dict, path: str) -> bytes | None:
    url, ts = caps[path]
    resp = session.get(snapshot_url(spec, ts, url), allow_404=True)
    return resp.content if resp is not None else None


def _qstart(text: str) -> int | None:
    m = _QRANGE.search(text)
    return int(m[1]) if m else None


def describe_candidates(session: PoliteSession, spec: dict, caps: dict, cands: dict) -> list[dict]:
    """Fetch the first page of each candidate to learn its date, first question and status."""
    from lxml import html as lhtml
    out = []
    for c in cands["dated"]:
        b = _fetch(session, spec, caps, c["index"])
        if b is None:
            continue
        info = legacy.dated_index(b)
        expected = info["content_pages"]
        have = {p.rsplit("/", 1)[1] for p in c["pages"].values()}
        text = " ".join(lhtml.fromstring(b.decode("utf-8", "replace")).text_content().split())
        out.append({**c, "date": info["date"], "q_start": _qstart(text), "status": "corrected",
                    "complete": bool(expected) and all(e in have for e in expected),
                    "pages": [c["index"]] + [c["pages"][n] for n in sorted(c["pages"])],
                    "title": info["title"]})
    for c in cands["folder"]:
        b = _fetch(session, spec, caps, c["pages"][0])
        if b is None:
            continue
        paras, info = legacy.folder_session([b])
        out.append({**c, "date": info["date"], "q_start": _qstart(" ".join(paras[:30])),
                    "status": info["transcript_status"], "flag": info["transcript_flag"],
                    "complete": True, "title": info["title"]})
    for c in cands["report"]:
        if not c["pdf"]:
            continue
        dates = _report_dates(session, spec, caps, c)
        if dates is None:
            continue
        out.append({**c, "dates": dates["dates"], "ev_in_report": dates["ev"], "caec": dates["caec"],
                    "status": "corrected", "complete": True, "pages": [c["pdf"]]})
    return out


def _report_dates(session, spec, caps, c) -> dict | None:
    """Session dates of a report, from its 'Witnesses' page (linked from the contents page)."""
    from urllib.parse import urljoin

    from lxml import html as lhtml
    contents = c["pages"].get(2) or c["pages"].get(1)
    if not contents:
        return None
    b = _fetch(session, spec, caps, contents)
    if b is None:
        return None
    doc = lhtml.fromstring(b.decode("utf-8", "replace"))
    caec = bool(re.search(r"Arms Export", " ".join(doc.text_content().split())[:3000], re.IGNORECASE))
    link = next((a.get("href") for a in doc.iter("a")
                 if a.get("href") and re.fullmatch(r"\s*Witnesses\s*", a.text_content(), re.IGNORECASE)), None)
    if not link:
        return None
    target = HOST_RE.sub("", urljoin(caps[contents][0], link.split("#")[0]))
    if target not in caps:
        return None
    b = _fetch(session, spec, caps, target)
    if b is None:
        return None
    text = " ".join(lhtml.fromstring(b.decode("utf-8", "replace")).text_content().split())
    seg = text[text.find("Witnesses"):]
    j = seg.find("List of printed written evidence")
    seg = seg[:j] if j > 0 else seg
    dates = sorted({d for d in (legacy.iso_date(m.group(0)) for m in legacy._WDATE.finditer(seg)) if d})
    return {"dates": dates, "ev": bool(re.search(r"\bEv\s?\d+", seg)), "caec": caec} if dates else None


def select_sessions(described: list[dict], committee_ids: dict[str, int], gap: dict[str, tuple[str, str, set]]) -> list[dict]:
    """One entry per session within each committee's gap.

    gap[com] = (start, first_api_date, api_dates). Versions of one session are grouped by
    (committee, date, first question number); a version whose first question is unknown joins the
    group for that date."""
    by_day: dict[tuple, list[dict]] = defaultdict(list)
    for c in described:
        if c["kind"] == "report":
            if not c.get("ev_in_report"):
                continue
            for d in c["dates"]:
                by_day[(c["committee"], d)].append({**c, "date": d, "q_start": None})
        elif c.get("date"):
            by_day[(c["committee"], c["date"])].append(c)
    sessions = []
    for (com, date), versions in sorted(by_day.items()):
        if com not in gap:
            continue
        start, first_api, api_dates = gap[com]
        if not (start <= date < first_api) or date in api_dates:
            continue
        groups: dict[int | None, list[dict]] = defaultdict(list)
        for v in versions:
            groups[v["q_start"]].append(v)
        known = [q for q in groups if q is not None]
        if None in groups and known:            # unknown first question: attach to the first session
            groups[min(known)] += groups.pop(None)
        for q, vs in sorted(groups.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
            # All versions, best first. Which one is used, and whether a comparison is possible,
            # is decided at shard time once each version has been parsed and checked for
            # completeness (choose_versions).
            vs = sorted(vs, key=lambda v: (not v.get("complete", True), RANK[v["kind"]],
                                            v.get("hc", ""), v.get("dir", "")))
            sessions.append({
                "committee": com, "committee_id": committee_ids[com], "date": date, "q_start": q,
                "key": f"wb.{com}.{date}.{q if q is not None else 'x'}",
                "candidates": [_slim(v) for v in vs],
                "n_versions": len(vs), "caec": any(v.get("caec") for v in vs),
                "versions": [f"{v['kind']}:{v.get('hc')}:{v.get('dir', v.get('yymmdd', ''))}" for v in vs]})
    return sessions


def observed_qrange(records: list[dict], max_step: int = 3) -> tuple[int, int] | None:
    """Question range actually held by a version that declares none (a report PDF): the longest
    chain of question numbers, in order of appearance, rising by 1..max_step each time. Isolated
    misprints in the source cannot stretch it (HC 586 prints 'Q38' and 'Q3' among Q438-495)."""
    qs = [r["q_number"] for r in records if r.get("q_number") is not None]
    if not qs:
        return None
    best_len, prev = [1] * len(qs), [-1] * len(qs)
    for i in range(len(qs)):
        for j in range(max(0, i - 50), i):
            if 1 <= qs[i] - qs[j] <= max_step and best_len[j] + 1 > best_len[i]:
                best_len[i], prev[i] = best_len[j] + 1, j
    end = max(range(len(qs)), key=lambda i: best_len[i])
    start = end
    while prev[start] != -1:
        start = prev[start]
    return qs[start], qs[end]


def question_coverage(records: list[dict], q_range: tuple[int, int] | None) -> float | None:
    """Share of the declared questions that actually appear as question numbers in the turns."""
    if q_range is None:
        return None
    want = set(range(q_range[0], q_range[1] + 1))
    have = {r["q_number"] for r in records if r.get("q_number") is not None}
    return len(want & have) / len(want)


def is_complete(records: list[dict], q_range: tuple[int, int] | None, min_cov: float) -> bool:
    """Complete = at least `min_cov` of the declared questions present. Reaching the last question
    is not enough: a capture can lack a block in the middle (observed: Q102-114 of Q89-127)."""
    cov = question_coverage(records, q_range)
    return True if cov is None else cov >= min_cov


def choose_versions(parsed: list[tuple[dict, list[dict], tuple | None]], min_cov: float,
                    end_tol: int) -> tuple[int | None, int | None]:
    """parsed = [(version, records, q_range)] in preference order (unparseable: records None).
    Returns (index of the version to use, index of the version to compare it with, or None).
    Use: the first complete version, else the first parseable one. Compare: a complete version of
    the other correction status starting at the same question and ending within `end_tol`."""
    ok = [i for i, (_, recs, _) in enumerate(parsed) if recs]
    if not ok:
        return None, None
    complete = [i for i in ok if is_complete(parsed[i][1], parsed[i][2], min_cov)]
    use = complete[0] if complete else ok[0]
    v, _, rng = parsed[use]
    if use not in complete or rng is None:
        return use, None
    other = "uncorrected" if v["status"] == "corrected" else "corrected"
    # Correction can renumber questions by one or two, which moves both ends of the range.
    alt = next((i for i in complete if i != use and parsed[i][0]["status"] == other
                and parsed[i][2] is not None and abs(parsed[i][2][0] - rng[0]) <= end_tol
                and abs(parsed[i][2][1] - rng[1]) <= end_tol), None)
    return use, alt


def _slim(v: dict) -> dict:
    keep = ("kind", "session", "committee", "hc", "dir", "yymmdd", "status", "flag", "complete", "title", "pages")
    return {k: v[k] for k in keep if k in v}


def parse_candidate(v: dict, blobs: list[bytes], date: str) -> tuple[list[str], dict] | None:
    """Raw bytes of one version -> (paragraphs, info). For a report PDF, the session on `date`."""
    if v["kind"] == "dated":
        return legacy.dated_session(blobs[0], blobs[1:])
    if v["kind"].startswith("folder"):
        return legacy.folder_session(blobs)
    if v["kind"] == "report":
        matches = [s for s in legacy.report_sessions(blobs[0]) if s[1]["date"] == date]
        return matches[0] if len(matches) == 1 else None
    raise ValueError(v["kind"])
