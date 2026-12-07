"""Name normalisation and matching for committee transcript speaker labels.

Labels in transcripts take forms such as "Chair", "Mr Roy", "Sir John Stanley", "Ms Stuart",
"Air Marshal Garwood", "Bernard Gray". Matching is token-based after stripping honorifics,
ranks and post-nominals. The rules are deliberately conservative: when a label could be two
different people, the result is "ambiguous" rather than a guess.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Honorifics, ranks and styles, stripped ONLY from the front of a name, and post-nominals,
# stripped ONLY from the end. The last remaining token is never stripped, so surnames that are
# also titles survive: "Mr Baron" -> ["baron"] (John Baron, FAC 2010-19), "Frank Field" -> ["frank", "field"].
PREFIX_TOKENS = frozenset(["mr", "mrs", "ms", "miss", "mx", "dr", "sir", "dame", "lord", "lady", "baroness", "baron", "viscount", "earl", "the", "rt", "hon", "right", "honourable", "rev", "revd", "reverend", "professor", "prof", "general", "lieutenant", "lieutenant-general", "major", "major-general", "brigadier", "colonel", "commodore", "admiral", "vice", "rear", "air", "marshal", "air-marshal", "chief", "captain", "commander", "wing", "group", "squadron", "sergeant", "field", "lt", "col", "gen", "maj", "brig", "adm", "cdre", "cdr"])
SUFFIX_TOKENS = frozenset(["mp", "qc", "kc", "cmg", "cbe", "obe", "mbe", "kcb", "kbe", "gcb", "dbe", "kcmg", "gcmg", "frs", "freng", "mep", "msp", "mla", "cb", "dso", "mc", "rn", "raf"])

PARTICLES = frozenset(["de", "da", "di", "del", "della", "der", "den", "du", "la", "le", "van", "von", "bin", "al", "el", "of", "y"])

_CHAIR_RE = re.compile(r"^(?:the\s+)?(?:chair|chairman|chairwoman|chairperson)$", re.IGNORECASE)


def _ascii_fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")


def name_tokens(name: str) -> list[str]:
    """Lower-case identity tokens: honorifics/ranks/post-nominals and bracketed notes removed.

    >>> name_tokens("The Right Hon. Mr Philip Hammond MP")
    ['philip', 'hammond']
    """
    # Apostrophes are dropped entirely ("O’Hara", "O'Hara" -> "ohara"); this must happen before
    # ASCII folding, which would otherwise delete the curly one and leave "OHara" vs "O'Hara".
    s = re.sub(r"['‘’ʼ`]", "", name)
    s = _ascii_fold(s)
    s = re.sub(r"\([^)]*\)", " ", s)          # "(Chair)", "(in the Chair)"
    s = s.replace(".", " ")
    s = re.sub(r"[^A-Za-z\- ]+", " ", s)
    toks = [t for t in (t.strip("-").lower() for t in s.split()) if t]
    while len(toks) > 1 and toks[0] in PREFIX_TOKENS:
        toks.pop(0)
    while len(toks) > 1 and toks[-1] in SUFFIX_TOKENS:
        toks.pop()
    return toks


def is_chair_label(label: str) -> bool:
    return bool(_CHAIR_RE.match(label.strip()))


def looks_like_person(label: str) -> bool:
    """Heuristic: could this text before a colon be a speaker label?

    1-7 tokens, no digits or sentence punctuation, every non-particle token capitalised.
    """
    label = label.strip()
    if not label or len(label) > 60 or re.search(r"[\d,;!?\"“”]", label):
        return False
    toks = label.split()
    if not 1 <= len(toks) <= 7:
        return False
    for t in toks:
        core = t.strip(".'’()-")
        if not core:
            continue
        if core.lower() in PARTICLES:
            continue
        if not core[0].isupper():
            return False
    return True


@dataclass(frozen=True)
class Person:
    """A named participant listed in a transcript header (e.g. Members present)."""
    display: str              # as printed, minus "(Chair)"
    tokens: tuple[str, ...]
    is_chair: bool = False
    also_present: bool = False   # listed under "... also present:", not "Members present:"


def label_matches(label_toks: list[str], person_toks: tuple[str, ...]) -> bool:
    """Surname (last token) equal and every other label token appears among the person's
    other tokens. "Mr Duncan Smith" matches "Iain Duncan Smith"; "Bernard Gray" does NOT
    match "James Gray"; a bare surname matches anyone with that surname."""
    if not label_toks or not person_toks:
        return False
    if label_toks[-1] != person_toks[-1]:
        return False
    rest = set(person_toks[:-1])
    return all(t in rest for t in label_toks[:-1])


def split_name_list(text: str) -> list[str]:
    """Split a "Members present:" list. Separators: ';' and ',' (both occur, sometimes mixed)
    and a final ' and '. A trailing full stop is dropped."""
    text = text.strip().rstrip(".").strip()
    parts = re.split(r"\s*[;,]\s*|\s+and\s+", text)
    return [p.strip() for p in parts if p and p.strip()]
