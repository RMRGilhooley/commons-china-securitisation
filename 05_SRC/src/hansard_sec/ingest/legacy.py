"""Parsers for pre-October-2013 select committee oral evidence (publications.parliament.uk layouts),
as preserved by the Internet Archive. Three layouts, all reduced to the paragraph list that
`evidence.parse_session` consumes:

  dated     corrected evidence in a report folder: an index page <hc>/<YYMMDD>01.htm (attendance
            table, witnesses, links) plus content pages <YYMMDD>02.htm, 03.htm, ...
  folder    one transcript per folder: c<hc>-<n>/ (corrected) or uc<hc>-<n>/ (uncorrected)
  report    corrected evidence printed in a report PDF ("Ev" pages, two-column layout)

Every function here is pure (bytes in, paragraphs out) and is tested on real archived samples.
"""
from __future__ import annotations

import io
import re

from lxml import html as lhtml

from .evidence import (
    _PRESENT_RE,
    _STRUCTURE_RE,
    _TURN_RE,
    html_paragraphs,
    lines_to_paragraphs,
)
from .names import looks_like_person

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
WEEKDAYS = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
_WDATE = re.compile(rf"(?:{WEEKDAYS})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTHS})\s+(\d{{4}})", re.IGNORECASE)
_DATE_ONLY = re.compile(rf"^(?:on\s+)?(?:{WEEKDAYS})?\s*\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTHS})\s+\d{{4}}\.?$", re.IGNORECASE)
_MNUM = {m.lower(): i for i, m in enumerate(MONTHS.split("|"), 1)}
SITE_NAV_END = "Topics"          # last item of the site navigation on every page
SITE_FOOTER_START = "A-Z index"  # first item of the site footer


def iso_date(text: str) -> str | None:
    m = _WDATE.search(text)
    return f"{int(m[3]):04d}-{_MNUM[m[2].lower()]:02d}-{int(m[1]):02d}" if m else None


_QRANGE = re.compile(r"Question(?:s| Numbers:?)\s*\[?\s*(\d+)\s*[-–]\s*(\d+)", re.IGNORECASE)


def declared_qrange(text: str) -> tuple[int, int] | None:
    """The question range a transcript declares ("Questions 89 - 127"; an index may list one range
    per panel, "Question Numbers: 1-22 ... 23-62"), as (first, last)."""
    ranges = [(int(a), int(b)) for a, b in _QRANGE.findall(text)]
    return (min(a for a, _ in ranges), max(b for _, b in ranges)) if ranges else None


def _long_date(iso: str) -> str:
    import datetime as dt
    d = dt.date.fromisoformat(iso)
    return f"{d.strftime('%A')} {d.day} {MONTHS.split('|')[d.month - 1]} {d.year}"


def _headings(b: bytes) -> list[str]:
    doc = lhtml.fromstring(b.decode("utf-8", "replace"))
    return [" ".join(e.text_content().split()) for e in doc.iter("h1", "h2", "h3", "h4", "h5")]


def site_content(paras: list[str]) -> list[str]:
    """Drop the parliament.uk navigation (up to 'Topics') and footer (from 'A-Z index')."""
    start = paras.index(SITE_NAV_END) + 1 if SITE_NAV_END in paras[:60] else 0
    end = next((i for i in range(start, len(paras)) if paras[i] == SITE_FOOTER_START), len(paras))
    return paras[start:end]


def _name_like(p: str) -> bool:
    if _STRUCTURE_RE.match(p) or _PRESENT_RE.match(p) or _RULE.match(p):
        return False          # "Examination of Witnesses" is capitalised like a name but is structure
    core = re.sub(r"\([^)]*\)", " ", p).strip()
    return bool(core) and ":" not in core and len(core) <= 60 and looks_like_person(core)


def normalise_members(paras: list[str]) -> list[str]:
    """Fold a one-name-per-paragraph attendance list into one 'Members present: a; b; c' paragraph.

    Handles 'Members present:' followed by names on separate paragraphs, and lists with no
    label at all (the uc layout), recognised by a '(Chair)' entry before the first turn."""
    first_turn = next((i for i, p in enumerate(paras) if _TURN_RE.match(p) and not _STRUCTURE_RE.match(p)
                       and not _PRESENT_RE.match(p)), len(paras))
    label = next((i for i in range(first_turn) if _PRESENT_RE.match(paras[i])
                  and not _PRESENT_RE.match(paras[i])["names"].strip()), None)
    if label is None:
        chair = next((i for i in range(first_turn) if re.search(r"\(chair\)", paras[i], re.IGNORECASE)
                      and _name_like(paras[i])), None)
        if chair is None:
            return paras
        paras = paras[:chair] + ["Members present:"] + paras[chair:]
        label, first_turn = chair, first_turn + 1
    j = label + 1
    names = []
    while j < len(paras) and _name_like(paras[j]):
        names.append(paras[j])
        j += 1
    if not names:
        return paras
    return paras[:label] + [paras[label].rstrip() + " " + "; ".join(names)] + paras[j:]


def _drop_continuation_header(paras: list[str]) -> list[str]:
    """Continuation pages repeat a strap (witness names) and the date before the text resumes."""
    for i, p in enumerate(paras[:4]):
        if _DATE_ONLY.match(p):
            return paras[i + 1:]
    return paras


# ---------------------------------------------------------------------------------------------
# folder layout: c<hc>-<n>/ and uc<hc>-<n>/
# ---------------------------------------------------------------------------------------------
def folder_status(title: str, paras: list[str]) -> tuple[str, str | None]:
    """('corrected'|'uncorrected', flag). The page title and the 'CORRECTED TRANSCRIPT' banner are
    authoritative; some corrected pages kept the uncorrected boilerplate, which is flagged."""
    head = " ".join(paras[:40])
    says_corrected = bool(re.search(r"\bcorrected evidence\b", title, re.IGNORECASE)
                          or re.search(r"\bCORRECTED TRANSCRIPT\b|\bthis is a corrected transcript\b", head, re.IGNORECASE))
    says_uncorrected = bool(re.search(r"\buncorrected\b", title, re.IGNORECASE)
                            or re.search(r"\bthis is an uncorrected transcript\b", head, re.IGNORECASE))
    if says_corrected and says_uncorrected:
        return "corrected", "title_corrected_but_uncorrected_notice"
    if says_corrected:
        return "corrected", None
    if says_uncorrected:
        return "uncorrected", None
    return "unknown", "no_status_marker"


def folder_session(pages: list[bytes]) -> tuple[list[str], dict]:
    paras_all: list[str] = []
    title, heads = "", []
    for k, b in enumerate(pages):
        if k == 0:
            title = (lhtml.fromstring(b.decode("utf-8", "replace")).findtext(".//title") or "").strip()
            heads = _headings(b)
        paras = site_content(html_paragraphs(b))
        paras_all += paras if k == 0 else _drop_continuation_header(paras)
    status, flag = folder_status(title + " " + " ".join(heads[:6]), paras_all)
    paras_all = normalise_members(paras_all)
    # The session date is a heading in the uc layout ("on Tuesday 12 June 2012") and a paragraph
    # in the c layout. "Prepared <date>" footers are not session dates and have no weekday.
    date = next((iso_date(x) for x in heads + paras_all[:40] if iso_date(x)), None)
    if date and not any(iso_date(p) for p in paras_all[:25]):
        paras_all = ["on " + _long_date(date)] + paras_all     # so the shared header parser sees it
    return paras_all, {"title": title, "transcript_status": status, "transcript_flag": flag, "date": date,
                       "q_range": declared_qrange(" ".join(paras_all[:40]))}


# ---------------------------------------------------------------------------------------------
# dated layout: <hc>/<YYMMDD>01.htm index + content pages
# ---------------------------------------------------------------------------------------------
def dated_index(b: bytes) -> dict:
    doc = lhtml.fromstring(b.decode("utf-8", "replace"))
    text = " ".join(doc.text_content().split())
    date = None
    for meta in doc.iter("meta"):
        if (meta.get("name") or "").lower() == "date":
            date = iso_date("Monday " + (meta.get("content") or ""))   # meta has no weekday
    date = iso_date(text) or date
    m = re.search(r"Taken before the (.+?Committee)", text)
    members = []
    marker = doc.xpath("//*[contains(translate(normalize-space(text()), 'MP', 'mp'), 'members present')]")
    if marker:
        table = marker[0].xpath("following::table[1]")
        if table:
            members = [" ".join(td.text_content().split()) for td in table[0].iter("td")]
            members = [x for x in members if x]
    # One "Witness:"/"Witnesses:" entry per panel; each runs up to its "Question Numbers" line.
    witnesses = [m[1].strip() for m in re.finditer(r"Witness(?:es)?:\s*(.+?)(?=Question Numbers|Witness(?:es)?:|$)", text)]
    hrefs = []
    for a in doc.iter("a"):
        h = (a.get("href") or "").split("#")[0]
        if re.fullmatch(r"\d{8}\.htm", h) and h not in hrefs:
            hrefs.append(h)
    return {"date": date, "committee": m[1] if m else None, "members": members,
            "witnesses": witnesses, "content_pages": [h for h in hrefs if not h.endswith("01.htm")],
            "title": (doc.findtext(".//title") or "").strip(), "q_range": declared_qrange(text)}


def dated_session(index: bytes, content_pages: list[bytes]) -> tuple[list[str], dict]:
    info = dated_index(index)
    header = []
    if info["committee"]:
        header.append(f"Oral evidence taken before the {info['committee']}")
    if info["date"]:
        header.append("on " + _long_date(info["date"]))     # with weekday, as the date parsers expect
    if info["members"]:
        header.append("Members present: " + "; ".join(info["members"]))
    for w in info["witnesses"]:
        header.append("Witnesses: " + w)
    body: list[str] = []
    for k, b in enumerate(content_pages):
        paras = site_content(html_paragraphs(b))
        body += _drop_continuation_header(paras) if k > 0 else paras
    return header + body, {"title": info["title"], "transcript_status": "corrected", "transcript_flag": None,
                           "date": info["date"], "n_content_pages": len(content_pages),
                           "expected_content_pages": info["content_pages"], "q_range": info["q_range"]}


# ---------------------------------------------------------------------------------------------
# report layout: corrected evidence printed in the report PDF ("Ev" pages, two columns)
# ---------------------------------------------------------------------------------------------
_EV_HEAD = re.compile(r"\bEv\s?\d+\b")
_STRAP = re.compile(rf"^\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}}\b")
_RULE = re.compile(r"^_{4,}$")
# A row whose left and right halves are separated at the gutter by less than this is one centred
# line ("Tuesday 12 June 2012"), not two column fragments. Measured on HC 114 (2012-13) Ev pages:
# word gaps in centred headings 2.2-3.5 pt; the two-column gutter 10-11.3 pt.
HEADING_GAP_PT = 6.0


def _rows(words: list[dict], tol: float = 2.5) -> list[list[dict]]:
    rows: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["top"], 1), w["x0"])):
        if rows and abs(rows[-1][0]["top"] - w["top"]) <= tol:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [sorted(r, key=lambda w: w["x0"]) for r in rows]


def pdf_page_lines(page) -> tuple[list[str], dict]:
    """Reading-order lines of one two-column evidence page.

    Rows whose words cross the column gutter are full-width (session headers, witness lines) and
    are emitted in place; between them, the left column is emitted before the right one. The
    production stamp, the running head ('Ev 37 ... Evidence') and the strap ('12 June 2012 <names>')
    are removed."""
    words = page.extract_words(x_tolerance=1.5, y_tolerance=2)
    info = {"ev_page": False, "source_line": None}
    rows = _rows(words)
    kept = []
    for i, r in enumerate(rows):
        t = " ".join(w["text"] for w in r)
        if t.startswith("cobber") or "Processed:" in t:
            continue
        if t.startswith("Source:"):
            info["source_line"] = t
            continue
        if _EV_HEAD.search(t) and "Evidence" in t and len(t) < 120:
            info["ev_page"] = True
            continue
        if info["ev_page"] and not kept and _STRAP.match(t):
            continue                                  # strap directly under the running head
        kept.append(r)
    if not kept:
        return [], info
    # Gutter = the x near the middle crossed by the fewest rows. The page is two-column when most
    # rows leave the gutter empty; the rows that do cross it are the full-width ones (a session's
    # first page has many: date, attendance, witnesses), so a count threshold would misfire there.
    W = page.width
    lo, hi = int(W / 2 - 50), int(W / 2 + 50)
    crossing = [0] * (int(W) + 2)
    for r in kept:
        for x in range(lo, hi):
            if any(w["x0"] < x < w["x1"] for w in r):
                crossing[x] += 1
    g = min(range(lo, hi), key=lambda x: crossing[x])
    two_col = crossing[g] <= 0.5 * len(kept)
    out, left, right = [], [], []

    def flush():
        out.extend(left)
        out.extend(right)
        left.clear()
        right.clear()

    for r in kept:
        L = [w for w in r if (w["x0"] + w["x1"]) / 2 < g]
        R = [w for w in r if (w["x0"] + w["x1"]) / 2 >= g]
        centred = bool(L and R) and min(w["x0"] for w in R) - max(w["x1"] for w in L) < HEADING_GAP_PT
        if not two_col or centred or any(w["x0"] < g - 1 and w["x1"] > g + 1 for w in r):
            flush()
            out.append(" ".join(w["text"] for w in r))
            continue
        lt = " ".join(w["text"] for w in L)
        rt = " ".join(w["text"] for w in R)
        if lt:
            left.append(lt)
        if rt:
            right.append(rt)
    flush()
    return out, info


def _fold_pdf_members(lines: list[str]) -> list[str]:
    out, i = [], 0
    while i < len(lines):
        m = _PRESENT_RE.match(lines[i])
        if m and not m["names"].strip():
            j, names = i + 1, []
            while j < len(lines) and not _RULE.match(lines[j]) and _name_like(lines[j]):
                names.append(lines[j])
                j += 1
            out.append(lines[i].rstrip() + " " + "; ".join(names))
            i = j
            continue
        out.append(lines[i])
        i += 1
    return out


def report_sessions(pdf: bytes) -> list[tuple[list[str], dict]]:
    """Split the oral evidence printed in a report PDF into sessions (one per dated header)."""
    import pdfplumber
    lines, sources = [], []
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        started = False
        for page in doc.pages:
            pl, info = pdf_page_lines(page)
            if not info["ev_page"]:
                if started:
                    break
                continue
            stop = next((k for k, x in enumerate(pl) if re.match(r"^Written evidence\b", x)), None)
            started = True
            if info["source_line"]:
                sources.append(info["source_line"])
            lines += pl[:stop] if stop is not None else pl
            if stop is not None:
                break
    lines = [x for x in lines if not _RULE.match(x)]
    starts = [k for k, x in enumerate(lines) if _DATE_ONLY.match(x)
              and any(_PRESENT_RE.match(y) for y in lines[k + 1:k + 4])]
    sessions = []
    for a, b in zip(starts, starts[1:] + [len(lines)]):
        block = _fold_pdf_members(lines[a:b])
        # keep the "Oral evidence / Taken before the X Committee" lines that precede the date
        pre = [x for x in lines[max(0, a - 2):a] if re.match(r"^(Oral evidence|Taken before)", x)]
        paras = lines_to_paragraphs(pre + block)
        status_src = " ".join(sources)
        sessions.append((paras, {"date": iso_date(lines[a]) or iso_date(" ".join(lines[a:a + 2])),
                                 "transcript_status": "corrected",
                                 "transcript_flag": None if re.search(r"CORRECTED", status_src) else "status_from_report",
                                 "title": None}))
    return sessions
