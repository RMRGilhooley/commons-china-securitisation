"""Select committee oral evidence from the UK Parliament Committees API.

Coverage: the API holds FAC/Defence transcripts from 15 Oct 2013 onwards (earlier sessions are
out of scope; see the decision log). Most sessions have an HTML rendering; a few (spring 2020)
exist only as PDF. Both are reduced to a list of paragraphs and segmented into speaker turns.

Turn classification (speaker_role):
  chair                 label "Chair" (identity = the member listed "(Chair)", if exactly one)
  member                label matches one name under "Members present:"
  member_also_present   label matches a name in a separately listed group ("X Committee Members
                        present:", "... member also present:", "Also present:")
  mp_not_listed         label matches no attendance list or witness, but names exactly one MP
                        sitting on that date (full name in people.json; HTML only)
  witness               label does not match a member but its surname occurs in the witness list
  ambiguous             a bare surname shared by a member and a witness ("Mr Gray" when James Gray MP
                        questions Bernard Gray), or several members plus a witness share it
  unknown               a person-like label matching nobody (HTML only)
chair/member/member_also_present/mp_not_listed are MPs' questioning turns. Whether that MP sat on
FAC/HCDC on that date is NOT decided here: it needs dated membership data (a later stage).
"""
from __future__ import annotations

import base64
import io
import logging
import re
from dataclasses import dataclass, field

from .http import PoliteSession
from .names import (
    Person,
    _ascii_fold,
    is_chair_label,
    label_matches,
    looks_like_person,
    name_tokens,
    split_name_list,
)
from .people import PeopleIndex

log = logging.getLogger(__name__)

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"], 1)}
_DATE_RE = re.compile(
    r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+(\d{1,2})(?:st|nd|rd|th)?\s+"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})")
# Attendance lists. Observed forms:
#   "Members present: A (Chair); B"                      -> main list
#   "Members present:"  + names in the next paragraph    -> main list
#   "Environmental Audit Committee member also present: C" -> listed separately
#   "Foreign Affairs Committee Members present: D and E"  -> listed separately
#   "Also present: F"                                     -> listed separately
_PRESENT_RE = re.compile(
    r"^\s*[-–•]?\s*(?P<who>[^:]{0,100}?)\b(?P<kind>members?\s+also\s+present|members?\s+present|also\s+present)"
    r"\s*:\s*(?P<names>.*)$", re.IGNORECASE | re.DOTALL)
_WITNESS_HDR_RE = re.compile(
    r"^\s*[-–•]?\s*(?:witness(?:es)?|witness\[es\]|(?-i:[IVX]{1,5}))\s*:", re.IGNORECASE)
# Paragraphs that are structure, never speech; skipped wherever they occur.
_STRUCTURE_RE = re.compile(
    r"^\s*[-–•]?\s*(?:questions?\s+\[?\d|witness(?:es)?(?:\[es\])?\s*:|witnesses\s*$|"
    r"examination\s+of\s+witness|written\s+evidence\s+from\s+witness|"
    r"ordered\s+by\s+the\s+house\s+of\s+commons\s+to\s+be\s+published|watch\s+the\s+meeting|"
    r"oral\s+evidence\s*:)|^\s*(?-i:[IVX]{1,5})\s*:", re.IGNORECASE)
_TURN_RE = re.compile(
    r"^(?:Q{1,2}\s*(?P<q>\d+)(?:\s*[-–]\s*\d+)?\s*)?(?P<label>[A-Z][^:]{0,59}?)\s*:\s*(?P<rest>.*)$", re.DOTALL)
_QONLY_RE = re.compile(r"^Q{1,2}\s*(\d+)(?:\s*[-–]\s*\d+)?$")
_PAGE_NO_RE = re.compile(r"^\d{1,3}$")
_FORUM_RE = re.compile(r"online\s+evidence\s+forum", re.IGNORECASE)


# ---------------------------------------------------------------------------------------------
# API index and documents
# ---------------------------------------------------------------------------------------------
def fetch_index(session: PoliteSession, api_url: str, committee_ids: list[int],
                page_size: int) -> dict[int, dict]:
    """All oral evidence records for the given committees, de-duplicated by record id (a joint
    session is listed under each committee). Adds `_queried_committee_ids`."""
    out: dict[int, dict] = {}
    for cid in committee_ids:
        skip, total = 0, None
        while total is None or skip < total:
            page = session.get_json(f"{api_url}/OralEvidence",
                                    params={"CommitteeId": cid, "take": page_size, "skip": skip})
            total = int(page["totalResults"])
            items = page.get("items") or []
            for it in items:
                rec = out.setdefault(int(it["id"]), it)
                rec.setdefault("_queried_committee_ids", [])
                if cid not in rec["_queried_committee_ids"]:
                    rec["_queried_committee_ids"].append(cid)
            if not items:
                break
            skip += page_size
        log.info("committee %s: %s oral evidence records", cid, total)
    return out


def api_date(rec: dict) -> str | None:
    for k in ("meetingDate", "activityStartDate", "publicationDate"):
        if rec.get(k):
            return str(rec[k])[:10]
    return None


def choose_document(rec: dict) -> tuple[str | None, str | None, str]:
    """Return (format, api_kind, reason). Prefer HTML; fall back to a PDF original."""
    files = (rec.get("document") or {}).get("files") or []
    kinds = {f.get("fileDataFormat"): f for f in files}
    if "Html" in kinds:
        return "html", "Html", "ok"
    orig = kinds.get("OriginalFormat")
    if orig and str(orig.get("fileName", "")).lower().endswith(".pdf"):
        return "pdf", "OriginalFormat", "ok"
    if not files:
        return None, None, "no_document"
    return None, None, "unsupported_format:" + ",".join(sorted(k for k in kinds if k))


def download_document(session: PoliteSession, api_url: str, oe_id: int, api_kind: str) -> bytes:
    payload = session.get_json(f"{api_url}/OralEvidence/{oe_id}/Document/{api_kind}")
    if not payload or not payload.get("data"):
        raise ValueError(f"oral evidence {oe_id}: empty {api_kind} document payload")
    return base64.b64decode(payload["data"])


# ---------------------------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------------------------
def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u00a0", " ").replace("\u200b", "")).strip()


def html_paragraphs(data: bytes) -> list[str]:
    from lxml import html as lhtml
    doc = lhtml.fromstring(data.decode("utf-8", errors="replace"))
    for bad in doc.xpath("//script|//style|//img"):
        bad.drop_tree()
    paras = []
    for el in doc.iter("p", "li"):
        if el.tag == "li" and el.xpath("ancestor::p"):
            continue
        t = _clean(el.text_content())
        if t:
            paras.append(t)
    return paras


def pdf_lines(data: bytes) -> list[str]:
    import pdfplumber
    lines = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            for ln in (page.extract_text() or "").splitlines():
                ln = _clean(ln)
                if ln:
                    lines.append(ln)
    return lines


def lines_to_paragraphs(lines: list[str]) -> list[str]:
    """Rebuild paragraphs from wrapped PDF lines. A line starts a new paragraph if it looks like a
    turn start or a structural line; otherwise it continues the previous one. Running footers
    ("Oral evidence: ... HC 415") and bare page numbers are dropped, so a turn that spans a page
    break is not cut. A spurious split is harmless: unrecognised labels are re-joined as
    continuation text by `segment_turns`."""
    paras: list[str] = []
    for i, ln in enumerate(lines):
        if _PAGE_NO_RE.match(ln):
            continue
        if re.match(r"^oral\s+evidence\s*:", ln, re.IGNORECASE) and i > 0:
            continue                      # running footer/header (keep the title line on page 1)
        starts = bool(_STRUCTURE_RE.match(ln) or _QONLY_RE.match(ln) or _PRESENT_RE.match(ln))
        m = _TURN_RE.match(ln)
        if m and (is_chair_label(m["label"]) or looks_like_person(m["label"])):
            starts = True
        if starts or len(paras) < 2:      # the first line (the committee title) stands alone
            paras.append(ln)
        elif paras[-1].endswith("-"):
            paras[-1] += ln               # keep the hyphen: "IRGC-" + "linked" -> "IRGC-linked"
        else:
            paras[-1] += " " + ln
    return paras


# ---------------------------------------------------------------------------------------------
# Header parsing
# ---------------------------------------------------------------------------------------------
@dataclass
class Header:
    date: str | None = None
    members: list[Person] = field(default_factory=list)
    witness_words: set[str] = field(default_factory=set)
    online_forum: bool = False
    title: str | None = None          # first paragraph, e.g. "Science and Technology Committee and Defence Committee"
    joint_title: bool = False         # the title names more than one committee


def _words(text: str) -> set[str]:
    """Lower-case word set, normalised exactly like names.name_tokens (apostrophes dropped)."""
    text = re.sub(r"['‘’ʼ`]", "", text)
    return set(re.findall(r"[a-z][a-z\-]*", _ascii_fold(text).lower()))


def header_date(paras: list[str], n: int = 25) -> str | None:
    for p in paras[:n]:
        m = _DATE_RE.search(p)
        if m:
            d, mon, y = int(m[1]), MONTHS[m[2].lower()], int(m[3])
            return f"{y:04d}-{mon:02d}-{d:02d}"
    return None


def _people_from(names_text: str, also: bool) -> list[Person]:
    out = []
    for raw in split_name_list(names_text):
        chair = bool(re.search(r"\((?:in\s+the\s+)?chair(?:man|woman)?\)", raw, re.IGNORECASE))
        display = _clean(re.sub(r"\([^)]*\)", " ", raw))
        toks = tuple(name_tokens(display))
        if toks:
            out.append(Person(display=display, tokens=toks, is_chair=chair, also_present=also))
    return out


def parse_header(paras: list[str], rec: dict) -> Header:
    h = Header(date=header_date(paras))
    if paras and re.search(r"committee", paras[0], re.IGNORECASE) and not _TURN_RE.match(paras[0]):
        h.title = paras[0]
        # "Sub-Committee" counts once; "X Committee and Y Committee" counts twice.
        h.joint_title = len(re.findall(r"committee\b", paras[0], re.IGNORECASE)) >= 2
    seen = set()
    for i, p in enumerate(paras):
        m = _PRESENT_RE.match(p)
        people = []
        if m:
            # Listed separately if qualified ("Foreign Affairs Committee Members present:") or "also".
            also = bool(m["who"].strip()) or "also" in m["kind"].lower()
            names = m["names"].strip()
            if not names and i + 1 < len(paras) and not _TURN_RE.match(paras[i + 1]) \
                    and not _STRUCTURE_RE.match(paras[i + 1]):
                names = paras[i + 1]            # "Members present:" with the names on the next line
            people = _people_from(names, also=also)
        for person in people:
            if person.tokens not in seen:
                seen.add(person.tokens)
                h.members.append(person)
        if _WITNESS_HDR_RE.match(p):
            h.witness_words |= _words(p)
        if _FORUM_RE.search(p):
            h.online_forum = True
    for w in rec.get("witnesses") or []:
        if w.get("name"):
            h.witness_words |= _words(w["name"])
    return h


# ---------------------------------------------------------------------------------------------
# Turn segmentation
# ---------------------------------------------------------------------------------------------
def classify_label(label: str, header: Header, allow_unknown: bool) -> tuple[str, Person | None, str] | None:
    """Return (role, member, match_status) or None if `label` is not a speaker label."""
    label = label.strip()
    if is_chair_label(label):
        chairs = [m for m in header.members if m.is_chair and not m.also_present]
        if not chairs:   # e.g. a joint session where every list is committee-qualified
            chairs = [m for m in header.members if m.is_chair]
        if len(chairs) == 1:
            return "chair", chairs[0], "chair"
        return "chair", None, "chair_unlisted" if not chairs else "chair_multiple"
    if not looks_like_person(label):
        return None
    toks = name_tokens(label)
    if not toks:
        return None
    matches = [m for m in header.members if label_matches(toks, m.tokens)]
    surname_in_witnesses = toks[-1] in header.witness_words
    if len(matches) == 1:
        if len(toks) == 1 and surname_in_witnesses:
            return "ambiguous", None, "member_witness_surname_clash"
        m = matches[0]
        return ("member_also_present" if m.also_present else "member"), m, "matched"
    if len(matches) > 1:
        if surname_in_witnesses:
            return "ambiguous", None, "members_and_witness_share_surname"
        roles = {("member_also_present" if m.also_present else "member") for m in matches}
        role = roles.pop() if len(roles) == 1 else "member"
        return role, None, "ambiguous_member"
    if surname_in_witnesses:
        return "witness", None, "witness_list"
    if len(toks) == 1:
        return None           # "Finally:", "Answer:" -> continuation text, not a speaker
    if allow_unknown:
        return "unknown", None, "unrecognised_label"
    return None


def segment_turns(paras: list[str], header: Header, allow_unknown: bool) -> tuple[list[dict], dict]:
    turns: list[dict] = []
    stats = {"n_paragraphs": len(paras), "n_skipped_structure": 0, "n_header_paragraphs": 0,
             "unrecognised_labels": {}, "started": False}
    cur = None
    pending_q = None
    for p in paras:
        if _STRUCTURE_RE.match(p) or (_PRESENT_RE.match(p) and len(p) < 400):
            stats["n_skipped_structure"] += 1
            continue
        mq = _QONLY_RE.match(p)
        if mq:
            pending_q = int(mq[1])
            continue
        m = _TURN_RE.match(p)
        cls = classify_label(m["label"], header, allow_unknown) if m else None
        if cls is not None and (cur is not None or cls[0] != "unknown"):
            role, member, status = cls
            if role == "unknown":
                stats["unrecognised_labels"][m["label"]] = stats["unrecognised_labels"].get(m["label"], 0) + 1
            q = int(m["q"]) if m["q"] else pending_q
            pending_q = None
            cur = {"label": m["label"].strip(), "role": role, "member": member, "status": status,
                   "q": q, "paras": [m["rest"].strip()] if m["rest"].strip() else []}
            turns.append(cur)
            stats["started"] = True
            continue
        if cur is None:
            stats["n_header_paragraphs"] += 1      # front matter before the first turn
            continue
        cur["paras"].append(p)
    return turns, stats


# ---------------------------------------------------------------------------------------------
# Session -> records
# ---------------------------------------------------------------------------------------------
_UNCORRECTED_NOTICE = re.compile(r"\buncorrected\s+(?:transcript|oral\s+evidence|evidence)\b", re.IGNORECASE)


def transcript_status_from_text(paras: list[str]) -> str:
    """'uncorrected' if the front matter says so ("This is an uncorrected transcript",
    "Uncorrected oral evidence"), else 'corrected'."""
    head = " ".join(paras[:40])
    return "uncorrected" if _UNCORRECTED_NOTICE.search(head) else "corrected"


def parse_session(paras: list[str], rec: dict, source_format: str, people: PeopleIndex,
                  in_scope_ids: set[int], api_url: str, *, meta: dict | None = None) -> tuple[list[dict], dict]:
    """Segment one evidence session into records.

    `rec` is a Committees API record (or a minimal stand-in). `meta` overrides record fields for
    other sources (the Internet Archive): record_prefix, source, source_file, source_url,
    oral_evidence_id, date (used when the transcript itself has no date), transcript_status,
    transcript_flag, major_heading, hc_number."""
    meta = meta or {}
    oe_id = meta["oral_evidence_id"] if "oral_evidence_id" in meta else int(rec["id"])
    header = parse_header(paras, rec)
    adate = api_date(rec) or meta.get("date")
    date = header.date or adate
    # Named distinctly: the loop below also unpacks a name-lookup status, and sharing one name
    # once overwrote the transcript status of every later turn (found in the 2026-11-26 full run).
    transcript_status = meta.get("transcript_status") or transcript_status_from_text(paras)
    turns, stats = segment_turns(paras, header, allow_unknown=(source_format == "html"))

    committees = rec.get("committees") or []
    c_ids = [int(c["id"]) for c in committees if c.get("id") is not None]
    c_names = [c.get("name") or "" for c in committees]
    titles = [b.get("title") for b in rec.get("committeeBusinesses") or [] if b.get("title")]
    hc = [h.get("number") for h in rec.get("hcNumbers") or [] if h.get("number")]

    pid_cache: dict[str, tuple[str | None, str]] = {}
    records = []
    roles: dict[str, int] = {}
    unrecognised: dict[str, int] = {}     # counted after the mp_not_listed upgrade below
    for seq, t in enumerate(turns):
        member: Person | None = t["member"]
        pid, pid_status = None, None
        if member is not None and date:
            if member.display not in pid_cache:
                pid_cache[member.display] = people.match_mp(member.display, date)
            pid, pid_status = pid_cache[member.display]
        elif t["role"] == "unknown" and date:
            # Not in any attendance list and not a listed witness. If the full label names exactly
            # one sitting MP (exact or given+family name, never surname-only), it is an MP whose
            # attendance was not recorded in the header (e.g. a substitute).
            cand, status = people.match_mp(t["label"], date)
            if cand and status in ("exact", "given_and_family"):
                t["role"], t["status"], pid, pid_status = "mp_not_listed", "people_json_" + status, cand, status
        roles[t["role"]] = roles.get(t["role"], 0) + 1
        if t["role"] == "unknown":
            unrecognised[t["label"]] = unrecognised.get(t["label"], 0) + 1
        text = "\n".join(t["paras"])
        records.append({
            "record_id": f"{meta.get('record_prefix', f'oe{oe_id}')}.{seq}",
            "arena": "committee_evidence",
            "date": date,
            "seq": seq,
            "source": meta.get("source", "committees_api"),
            "source_file": meta.get("source_file", f"{oe_id}/document.{source_format}"),
            "source_version": None,
            "source_url": meta.get("source_url", f"{api_url}/OralEvidence/{oe_id}/Document/"
                                                 f"{'Html' if source_format == 'html' else 'OriginalFormat'}"),
            "major_heading": meta.get("major_heading", "; ".join(titles) or None),
            "minor_heading": None,
            "speaker_name": member.display if member else t["label"],
            "speaker_label": t["label"],
            "speaker_role": t["role"],
            "person_id": pid,
            "datadotparl_id": people.datadotparl.get(pid) if pid else None,
            "id_source": pid_status,
            "speakeroffice": None,
            "speech_type": None,
            "nospeaker": False,
            "colnum": None,
            "time_raw": None,
            "oral_evidence_id": oe_id,
            "committee_ids": ";".join(map(str, c_ids)) or None,
            "committee_names": "; ".join(c_names) or None,
            # True when anyone beyond a single in-scope committee may be present: the API lists
            # another committee, the title names several committees, or a separate list exists.
            # A flag to check membership downstream, not a membership decision.
            "other_committee_present": any(c not in in_scope_ids for c in c_ids) or header.joint_title
                                       or any(m.also_present for m in header.members)
                                       or bool(meta.get("other_committee_present")),
            "hc_number": meta.get("hc_number", "; ".join(hc) or None),
            "q_number": t["q"],
            "online_forum": header.online_forum,
            "source_format": source_format,
            "transcript_status": transcript_status,
            "transcript_flag": meta.get("transcript_flag"),
            "match_status": t["status"],
            "text": text,
            "n_paragraphs": len(t["paras"]),
            "n_words": len(text.split()),
        })
    diag = {
        "oral_evidence_id": oe_id, "api_date": adate, "header_date": header.date, "date": date,
        "date_source": "header" if header.date else "api",
        "date_mismatch": bool(header.date and adate and header.date != adate),
        "source_format": source_format, "n_members_listed": len(header.members),
        "transcript_status": transcript_status, "transcript_flag": meta.get("transcript_flag"),
        "n_turns": len(turns), "roles": roles, "online_forum": header.online_forum,
        "header_title": header.title, "joint_title": header.joint_title,
        "committee_ids": c_ids,
        **{k: v for k, v in stats.items() if k not in ("started", "unrecognised_labels")},
        "unrecognised_labels": unrecognised,
        "no_turns_found": not stats["started"],
    }
    return records, diag
