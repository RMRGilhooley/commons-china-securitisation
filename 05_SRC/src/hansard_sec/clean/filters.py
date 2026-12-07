"""Record-level rules for stage 20_clean: which ingest records leave the corpus, and why.

Each dropped record gets exactly one reason, the first that applies, in this order
(the order of the corpus flow table):

  no_speaker             ParlParse procedural items (nospeaker="true": headings, "rose—", divisions text)
  online_forum           committee session 644, a written forum rather than an oral hearing
  witness                committee witnesses (only MPs' questioning enters the corpus)
  evidence_unattributed  committee turns marked ambiguous or unknown at ingest
  presiding_officer      the Speaker, Deputy Speakers, Speaker-Elect and chairs of a Committee of the
                         whole House, by office label or, where newer files give no label, by the
                         dated roster in 04_Data/Codebook/presiding_officers.csv (any chamber or
                         Westminster Hall speech in a spell); any MP while presiding, found from
                         the "[X in the Chair]" markers (Westminster Hall chairs speak under their own
                         names); and anyone who opens a speech with "Order." in a debate section, for
                         all their speeches in that section (temporary chairs have no label or marker)
  no_person_id           speakers that resolve to no person ("Hon. Members", unresolved names)
  under_min_words        fewer than corpus.min_words words AFTER the text rules (see pipeline)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..ingest.names import label_matches, name_tokens

REASONS = ["no_speaker", "online_forum", "witness", "evidence_unattributed", "presiding_officer",
           "no_person_id", "under_min_words"]

# Offices and speaker names that preside in the chamber. Matched against the whole field.
PRESIDING_RE = re.compile(          # spellings seen in the full run: "Mr. Deputy Speaker", "TheTemporary Chair"
    r"^(?:the\s*)?(?:(?:mr|madam|madame)\.?\s+)?(?:first\s+|second\s+|third\s+)?(?:deputy\s+)?"
    r"(?:speaker(?:-elect)?|chair(?:man|woman|person)?(?:\s+of\s+ways\s+and\s+means)?"
    r"|temporary\s*chair(?:man|woman)?)\.?$",
    re.IGNORECASE)
CHAIR_MARKER_RE = re.compile(r"\[\s*([^\[\]]{2,80}?)\s+in\s+the\s+Chair\s*\]", re.IGNORECASE)
# Only the chair opens a speech with "Order." (Members raising one say "On a point of order").
ORDER_OPENER_RE = re.compile(r"^\s*Order[.!,]")
_NAME_SUFFIXES = {"jnr", "junior", "jr"}
# The House resumes after a Committee of the whole House: the committee chair stops presiding.
CHAIR_RESET_RE = re.compile(r"\b(?:resumed|resumes|took|takes)\s+the\s+Chair\b|\bHouse\s+resumed\b", re.IGNORECASE)


def is_presiding_label(value: str | None) -> bool:
    return bool(value) and bool(PRESIDING_RE.match(value.strip()))


Roster = dict[str, list[tuple[str, str, str]]]      # person_id -> [(start, end, office)], ISO dates


def load_roster(path) -> Roster:
    """Dated Speaker / Deputy Speaker spells (04_Data/Codebook/presiding_officers.csv).
    An empty end date means still in office."""
    import csv
    roster: Roster = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            roster.setdefault(row["person_id"], []).append(
                (row["start"], row["end"] or "9999-12-31", row["office"]))
    return roster


def roster_office(roster: Roster, person_id: str | None, date: str | None) -> str | None:
    for start, end, office in roster.get(person_id or "", []):
        if date and start <= date <= end:
            return office
    return None


@dataclass
class ChairState:
    """Who presides, tracked through one sitting file in record order."""
    person_id: str | None = None
    surname: str | None = None
    markers: list[dict] = field(default_factory=list)


def _person_tokens(name: str) -> tuple[str, ...]:
    toks = name_tokens(name)
    while len(toks) > 1 and toks[-1] in _NAME_SUFFIXES:     # "Ian Paisley Jnr"
        toks.pop()
    return tuple(toks)


def _resolve_marker(name: str, speakers: dict[str, tuple[str, ...]]) -> str | None:
    """Person id of the one speaker in this sitting whose name fits the marker, else None.
    Tried in turn: exact tokens; label_matches ("Mr Duncan Smith"); then surname alone, if exactly
    one speaker in the sitting has it ("Mr Mike Weir" -> Michael Weir, "Mr Jim Hood" -> Jimmy Hood)."""
    toks = _person_tokens(name)
    if not toks:
        return None
    for test in (lambda st: toks == st,
                 lambda st: label_matches(list(toks), st),
                 lambda st: bool(st) and st[-1] == toks[-1]):
        fits = [pid for pid, st in speakers.items() if test(st)]
        if len(fits) == 1:
            return fits[0]
        if len(fits) > 1:
            return None                  # two people fit: do not guess
    return None


def debate_sections(records: list[dict]) -> list[int]:
    """Debate section number of each record: a run of records with the same major and minor heading."""
    sections, sec, prev = [], -1, object()
    for r in records:
        key = (r.get("major_heading"), r.get("minor_heading"))
        if key != prev:
            sec, prev = sec + 1, key
        sections.append(sec)
    return sections


def presiding_flags(records: list[dict], roster: Roster | None = None
                    ) -> tuple[list[str | None], list[str | None], list[dict]]:
    """For one sitting file's records (sorted by seq), return per record:
    - the presiding label that matched ("office:<value>", "name:<value>", "roster:<office>",
      "chair_marker", "order_chair"), or None
    - the surname of the chair presiding at that point (for removing vocatives), or None
    and the list of chair markers found, with their resolution.
    """
    speakers: dict[str, tuple[str, ...]] = {}
    for r in records:
        if r.get("person_id") and r.get("speaker_name") and r["person_id"] not in speakers:
            speakers[r["person_id"]] = _person_tokens(r["speaker_name"])
    sections = debate_sections(records)
    # Whoever opens a speech with "Order." presides in that section (temporary chairs, Fathers of
    # the House at a Speaker election, Westminster Hall chairs whose marker did not resolve).
    order_chair: set[tuple[int, str]] = {
        (s, r["person_id"]) for s, r in zip(sections, records)
        if r.get("person_id") and not r.get("nospeaker") and ORDER_OPENER_RE.match(r.get("text") or "")}

    state = ChairState()
    prev = {"major_heading": None, "minor_heading": None}
    labels: list[str | None] = []
    surnames: list[str | None] = []

    def update(text: str | None, where: str, rec: dict) -> None:
        if not text:
            return
        found = list(CHAIR_MARKER_RE.finditer(text))
        if found:
            name = found[-1].group(1).strip()
            pid = _resolve_marker(name, speakers)
            state.person_id = pid
            words = re.findall(r"[^\W\d_][\w’'\-]*", name)
            state.surname = words[-1] if pid and words else None
            state.markers.append({"record_id": rec.get("record_id"), "where": where, "name": name,
                                  "person_id": pid})
        elif where == "nospeaker" and CHAIR_RESET_RE.search(text):
            state.person_id = state.surname = None

    for sec, r in zip(sections, records):
        for h in ("major_heading", "minor_heading"):    # a heading precedes the records it labels
            if r.get(h) != prev[h]:
                update(r.get(h), h, r)
                prev[h] = r.get(h)

        label = None
        if is_presiding_label(r.get("speakeroffice")):
            label = f"office:{r['speakeroffice'].strip()}"
        elif is_presiding_label(r.get("speaker_name")):
            label = f"name:{r['speaker_name'].strip()}"
        elif roster and (off := roster_office(roster, r.get("person_id"), r.get("date"))):
            label = f"roster:{off}"
        elif state.person_id and r.get("person_id") == state.person_id:
            label = "chair_marker"
        elif r.get("person_id") and (sec, r["person_id"]) in order_chair:
            label = "order_chair"
        labels.append(label)
        surnames.append(state.surname)
        # a marker inside a record's text applies from the next record on
        update(r.get("text"), "nospeaker" if r.get("nospeaker") else "speech", r)
    return labels, surnames, state.markers


def drop_reason(r: dict, presiding: str | None, keep_roles: frozenset[str], drop_forum: bool) -> str | None:
    """The first record-level reason that applies (text-based under_min_words is decided later)."""
    evidence = r.get("arena") == "committee_evidence"
    if not evidence and r.get("nospeaker"):
        return "no_speaker"
    if evidence:
        if drop_forum and r.get("online_forum"):
            return "online_forum"
        role = r.get("speaker_role")
        if role == "witness":
            return "witness"
        if role not in keep_roles:
            return "evidence_unattributed"
    elif presiding:
        return "presiding_officer"
    if not r.get("person_id"):
        return "no_person_id"
    return None
