"""Text rules for stage 20_clean (Methodology: honorifics, formal greetings and constituency
references are removed before the word threshold is applied).

Rules, in the order they run (each counted in the returned Counter):

  stage_direction   "[Interruption.]", "[Hon. Members: “Hear, hear.”]", "[X in the Chair]",
                    "[Official Report, ...]", "***"
  reference         "the hon. Member for Penrith and The Border (Rory Stewart)" -> "the Member";
                    "my right hon. Friend the Foreign Secretary" -> "the Foreign Secretary"
                    (runs before the greetings: the full stop in "hon." would end a sentence early)
  constituency_fallback   a "Member for X" whose X is not in the gazetteer, matched by shape
  constituency      "my constituency of Stockport" -> "my constituency"
  chair_greeting    a sentence containing "under your chairmanship" or "to see you in the Chair"
  thanks_vocative   "Thank you, Mr Speaker." / "Thank you, Chair."
  vocative          "Mr Speaker," / ", Madam Deputy Speaker." / "Chair, ..." / ", Mr Howarth."
                    (the last only for the presiding chair's own surname, passed in by the caller)
  beg_to_move       "I beg to move," (the motion that follows is kept)

Removals at the start of a sentence capitalise what follows ("Mr Speaker, it is" -> "It is").
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from ..ingest.names import looks_like_person

_CAP = "\x01"          # marks a position where a sentence may now start with a lower-case letter

# ---- stage directions --------------------------------------------------------------------
_STAGE_RE = re.compile(
    r"\[\s*(?:Interruption|Laughter|Applause|Hon\.?\s+Members?\s*:[^\]]*|[^\[\]]{1,80}?\s+in\s+the\s+Chair"
    r"|Official\s+Report[^\]]*|Sitting\s+suspended[^\]]*|Proceedings?\s+(?:interrupted|suspended)[^\]]*)"
    r"\s*\.?\s*\]\.?",
    re.IGNORECASE)
_ASTERISKS_RE = re.compile(r"\*{3,}")

# ---- greetings and vocatives -------------------------------------------------------------
_PRESIDING_VOC = r"(?:Mr|Madam|Madame|Mrs|Ms)\s+(?:Deputy\s+)?(?:Speaker|Chair(?:man|woman|person)?)"
_CHAIR_GREETING_RE = re.compile(
    r"[^.!?\n]*\b(?:under\s+your\s+(?:chair(?:man|woman|person)?ship|stewardship)|to\s+see\s+you\s+in\s+the\s+Chair)"
    r"\b[^.!?\n]*(?:[.!?]+|$)\s*",
    re.IGNORECASE)
_THANKS_RE = re.compile(
    rf"\bThank\s+you(?:\s+(?:very|so)\s+much)?(?:\s+indeed)?\s*,?\s*(?:{_PRESIDING_VOC}|Chair(?:man|woman)?)\s*[.!]?\s*")
_VOC_RE = re.compile(rf"\s*,?\s*\b{_PRESIDING_VOC}\b\s*,?")
# A bare "Chair" is a vocative only in these positions: "Chair, ..." at the start; ", Chair." at the end
_BARE_CHAIR_START_RE = re.compile(r"(?:^|(?<=[.!?]\s)|(?<=\x01)|(?<=\x01\s))Chair(?:man|woman)?\s*,\s*",
                                  re.MULTILINE)
_BARE_CHAIR_END_RE = re.compile(r"\s*,\s*Chair(?:man|woman)?\s*(?=[.!?;]|$)", re.MULTILINE)
_BEG_RE = re.compile(r"\bI\s+beg\s+to\s+move\s*,?\s*")

# ---- honorific references ----------------------------------------------------------------
_H1 = r"(?:(?:right|rt\.?)\s+)?(?:hon\.|hon\b|honourable)"
# "hon.", "right hon.", "right hon. and hon.", "hon. or right hon.", "right hon. and learned"
_HON = rf"{_H1}\s+(?:(?:and|or)\s+{_H1}\s+)?(?:and\s+(?:learned|gallant|reverend)\s+)?"
_DET = r"(?P<det>(?:the|my|our|your|his|her|their|this|that|these|those|an?)\s+)?"
_NOUN = r"(?P<noun>Members?|Gentlem[ae]n|Lad(?:y|ies)|Friends?|Gentlewom[ae]n)\b"
_REF_HON_RE = re.compile(rf"\b{_DET}{_HON}{_NOUN}", re.IGNORECASE)
_REF_FOR_RE = re.compile(rf"\b{_DET}(?P<noun>Members?)(?=\s+for\s)")       # "the Member for X", no "hon."
_AND_RE = re.compile(r",?\s+and\s+(?:for\s+)?|,\s+for\s+")      # "Members for A and B", "for A, for B"
_FRIEND_MEMBER_RE = re.compile(rf"\s+the\s+(?:{_HON})?Members?\b", re.IGNORECASE)
_FRIEND_OFFICE_RE = re.compile(r"\s+(?=the\s+(?!(?:right\s+|rt\.?\s+)?(?:hon\.?\s+)?Members?\b)[A-Z])")
_FOR_RE = re.compile(r"\s+for\s+")
_PAREN_RE = re.compile(r"\s*\(([^()]{1,80})\)")
_CONSTITUENCY_OF_RE = re.compile(r"\b(?P<head>(?:my|his|her|their|your|the)\s+(?:former\s+)?constituency)\s+of\s+",
                                 re.IGNORECASE)
_FALLBACK_RE = re.compile(r"[A-Z][\w’'\-]*(?:\s+(?:(?:and|upon|on|the|of|in|under|with|by|de|le)\s+)?[A-Z][\w’'\-]*){0,6}")
_TRAIL = ",.;:?!)\"”’'—–-"
_POSSESSIVE_RE = re.compile(r"(?:’s|'s|’|')$")
_PLURAL_NOUNS = {"members", "gentlemen", "ladies", "friends", "gentlewomen"}
_MAX_CONS_WORDS = 9


def norm_place(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[-–—]", " ", s)
    s = re.sub(r"[.,'`]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def gazetteer_from_people(data: dict) -> frozenset[str]:
    """Normalised names of every Commons constituency in ParlParse people.json (all periods)."""
    names = set()
    for p in data.get("posts", []):
        if p.get("organization_id") == "house-of-commons":
            n = (p.get("area") or {}).get("name")
            if n:
                names.add(norm_place(n))
                # "Richmond (Yorks)" is often said as plain "Richmond"
                bare = re.sub(r"\s*\([^)]*\)\s*", " ", n).strip()
                if bare and bare != n:
                    names.add(norm_place(bare))
    return frozenset(names)


def match_constituency(text: str, pos: int, gazetteer: frozenset[str]) -> int | None:
    """End offset of the longest gazetteer constituency starting at text[pos], else None."""
    # Dashes end a word ("Sefton Central—mentioned"); brackets may belong to the name ("Richmond (Yorks)").
    words = list(re.finditer(r"[^\s–—]+", text[pos:pos + 200]))[:_MAX_CONS_WORDS]
    for n in range(len(words), 0, -1):
        end = pos + words[n - 1].end()
        raw = text[pos:end]
        for cand in (raw.rstrip(",.;:?!\"”"), _POSSESSIVE_RE.sub("", raw.rstrip(_TRAIL)).rstrip(_TRAIL)):
            if cand and norm_place(cand) in gazetteer:
                return pos + len(cand)
    return None


def _cap_sentinel(text: str, start: int) -> str:
    """Sentinel if position `start` opens a sentence (text start, line start or after . ! ?)."""
    before = text[:start].rstrip(" \t\"“‘")
    return _CAP if (not before or before.endswith(("\n", ".", "!", "?", _CAP))) else ""


def _sub_counted(rx: re.Pattern, text: str, counts: Counter, key: str, repl: str = " ") -> str:
    def f(m: re.Match) -> str:
        counts[key] += 1
        return repl + _cap_sentinel(m.string, m.start())
    return rx.sub(f, text)


def _replace_references(text: str, gazetteer: frozenset[str], placeholder: dict, counts: Counter,
                        fallbacks: Counter) -> str:
    spans: list[tuple[int, int, str]] = []
    taken_until = 0
    cands = sorted([(m, "hon") for m in _REF_HON_RE.finditer(text)] +
                   [(m, "for") for m in _REF_FOR_RE.finditer(text)], key=lambda x: x[0].start())
    for m, kind in cands:
        if m.start() < taken_until:
            continue
        end = m.end()
        noun = m.group("noun").lower()
        plural = noun in _PLURAL_NOUNS
        office = False
        is_member = noun.startswith("member")
        if noun.startswith("friend"):
            fm = _FRIEND_MEMBER_RE.match(text, end)
            if fm:
                end, plural = fm.end(), fm.group().rstrip().lower().endswith("members")
                is_member = True
            elif _FRIEND_OFFICE_RE.match(text, end):
                office = True
                end = _FRIEND_OFFICE_RE.match(text, end).end()
        has_cons = False
        if not office:
            # Only "Member(s)" takes a constituency: "thank my hon. Friend for Monday’s debate".
            fr = _FOR_RE.match(text, end) if is_member else None
            if fr:
                cend = match_constituency(text, fr.end(), gazetteer)
                if cend is None:
                    fb = _FALLBACK_RE.match(text, fr.end())
                    if fb:
                        cend = fr.end() + len(fb.group().rstrip(_TRAIL))
                        fallbacks[text[fr.end():cend]] += 1
                        counts["constituency_fallback"] += 1
                if cend is not None:
                    end, has_cons = cend, True
                    while plural:                # "the hon. Members for Ilford North (X) and Ilford South (Y)"
                        pm = _PAREN_RE.match(text, end)
                        after = pm.end() if pm and looks_like_person(pm.group(1)) else end
                        am = _AND_RE.match(text, after)
                        nxt = match_constituency(text, am.end(), gazetteer) if am else None
                        if nxt is None:
                            break
                        end = nxt
            pm = _PAREN_RE.match(text, end)
            if pm and looks_like_person(pm.group(1)):
                end = pm.end()
        if kind == "for" and not has_cons:
            continue                     # "the Member for ..." with nothing place-like after it
        det = (m.group("det") or "").strip().lower()
        if office:
            repl = ""
        else:
            word = placeholder["plural"] if plural else placeholder["singular"]
            if det in ("this", "that", "these", "those"):
                repl = f"{det} {word}"
            elif det in ("a", "an"):
                repl = f"a {word}"
            elif det:
                repl = f"the {word}"
            else:
                repl = word
        spans.append((m.start(), end, repl))
        taken_until = end
        counts["reference"] += 1
    if not spans:
        return text
    out, last = [], 0
    for s, e, r in spans:
        out.append(text[last:s])
        out.append(_cap_sentinel(text, s) + r)
        last = e
    out.append(text[last:])
    return "".join(out)


def _replace_constituency_of(text: str, gazetteer: frozenset[str], counts: Counter) -> str:
    out, last = [], 0
    for m in _CONSTITUENCY_OF_RE.finditer(text):
        if m.start() < last:
            continue
        end = match_constituency(text, m.end(), gazetteer)
        if end is None:
            continue
        out.append(text[last:m.start()])
        out.append(m.group("head"))
        last = end
        counts["constituency"] += 1
    out.append(text[last:])
    return "".join(out)


def _tidy(text: str) -> str:
    paras = []
    for p in text.split("\n"):
        p = re.sub(r"[ \t]+", " ", p)
        p = re.sub(r" +([,.;:?!])", r"\1", p)
        p = re.sub(r",\s*([,.;:?!])", r"\1", p)          # ", ." -> "."
        p = re.sub(r"([.;:?!])\s*,", r"\1", p)           # ". ," -> "."
        p = re.sub(r"\(\s*\)", "", p)
        p = re.sub(r"^[\s,;:.]+", "", p)
        # capitalise only where a removal opened a sentence
        p = re.sub(rf"{_CAP}+\s*([\"“‘]?)([a-z])", lambda m: m.group(1) + m.group(2).upper(), p)
        p = p.replace(_CAP, "")
        p = re.sub(r"[ \t]+", " ", p).strip()
        if p and re.search(r"\w", p):
            paras.append(p)
    return "\n".join(paras)


def clean_text(text: str, gazetteer: frozenset[str], placeholder: dict, *, chair_surname: str | None = None,
               counts: Counter | None = None, fallbacks: Counter | None = None) -> str:
    """Apply the 20_clean text rules to one record's text (paragraphs separated by newlines)."""
    counts = counts if counts is not None else Counter()
    fallbacks = fallbacks if fallbacks is not None else Counter()
    if not text:
        return ""
    t = _sub_counted(_STAGE_RE, text, counts, "stage_direction")
    t = _sub_counted(_ASTERISKS_RE, t, counts, "stage_direction")
    # References first: the full stop in "hon." would otherwise end a greeting sentence early.
    t = _replace_references(t, gazetteer, placeholder, counts, fallbacks)
    t = _replace_constituency_of(t, gazetteer, counts)
    t = _sub_counted(_CHAIR_GREETING_RE, t, counts, "chair_greeting", repl="")
    t = _sub_counted(_THANKS_RE, t, counts, "thanks_vocative", repl="")
    t = _sub_counted(_VOC_RE, t, counts, "vocative")
    t = _sub_counted(_BARE_CHAIR_START_RE, t, counts, "vocative", repl="")
    t = _sub_counted(_BARE_CHAIR_END_RE, t, counts, "vocative", repl="")
    if chair_surname:
        rx = re.compile(r"\s*,\s*(?:Mr|Mrs|Ms|Miss|Madam|Sir|Dame|Dr)\s+(?:[A-Z][\w’'\-]+\s+)?"
                        + re.escape(chair_surname) + r"\b\s*(?=[,.!?;:—]|$)", re.MULTILINE)
        t = _sub_counted(rx, t, counts, "vocative", repl="")
    t = _sub_counted(_BEG_RE, t, counts, "beg_to_move", repl="")
    return _tidy(t)


def n_words(text: str) -> int:
    return len(text.split())


# ---- public petitions ------------------------------------------------------------------------
# A petition presented in the chamber is filed under the presenting MP, but after the MP's own
# introduction the words are the petitioners'. Only records under a "Petition(s)" heading are
# touched; Westminster Hall "e-petition ..." debates are ordinary MP speeches and are left alone.
PETITION_HEADING_RE = re.compile(r"^\s*(?:petitions?|peittions?)\b", re.IGNORECASE)   # "PEITTIONS" (2012)
# The MP presents the petition in the first sentence ("I rise to present a petition on behalf of...").
# Headings are not enough: ParlParse carries a heading over to later records, and petitions also
# turn up under the previous section's heading. "e-petition" debates are ordinary speeches.
_PRESENTS_RE = re.compile(
    r"\b(?:present(?:s|ed|ing)?|tabl(?:e|es|ed|ing)|hand(?:s|ed|ing)?\s+in|lay(?:s|ing)?)\b[^.?!]{0,80}(?<!e-)\bpetitions?\b",
    re.IGNORECASE)
_FIRST_SENTENCE_RE = re.compile(r"^[^.?!]*[.?!]?")
# Where the petitioners' own text begins: at the start of the text, a paragraph or a sentence.
_PETITION_START_RE = re.compile(
    r"(?:^|(?<=\n)|(?<=[.?!:;][\"”’)]\s)|(?<=[.?!:;]\s))\s*"
    r"(?:the\s+(?:humble\s+)?petition\s+of\b|this\s+is\s+a\s+petition\s+of\b"
    r"|(?:the|this)\s+(?:first\s+|second\s+|third\s+)?petition\s+(?:states|reads|says|is\s+as\s+follows)\b"
    r"|following\s+is\s+the\s+full\s+text\s+of\s+the\s+petition\b|to\s+the\s+house\s+of\s+commons\b"
    r"|sheweth\b|declares?\s+that\b|shows\s+that\b|that\s+the\s+petitioners?\b|the\s+petitioners?\b"
    r"|wherefore\s+your\s+petitioners?\b|\[P\d+\])",
    re.IGNORECASE)


def is_petition_record(major_heading: str | None, minor_heading: str | None, text: str | None = None) -> bool:
    """A petition presentation: under a Petition(s) heading, or presenting one in the first sentence."""
    if any(h and PETITION_HEADING_RE.match(h) for h in (major_heading, minor_heading)):
        return True
    first = _FIRST_SENTENCE_RE.match((text or "").lstrip())
    return bool(first and _PRESENTS_RE.search(first.group()))


def strip_petition_text(text: str) -> tuple[str, int]:
    """Cut a presented petition's text from the sentence where it begins, keeping the MP's own words
    before it. Returns (kept text, number of words cut)."""
    m = _PETITION_START_RE.search(text or "")
    if not m:
        return text, 0
    kept = text[:m.start()].rstrip()
    return kept, n_words(text) - n_words(kept)
