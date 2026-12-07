"""Sentence segmentation for stage 25_window.

pysbd (Sadvilkar & Neumann 2020, rule-based and deterministic) splits each paragraph; sentences
never cross a paragraph break. Two Hansard-specific adjustments, both set in params.yaml
(windowing.segmenter):

- extra abbreviations: "hon." and "rt." never end a sentence ("The hon. Gentleman"), and
  "Cm. 9876", "Vol. 596, c. 123" do not break before a number;
- a piece that does not end in terminal punctuation (. ? ! … with optional closing quotes or
  brackets) is joined to the next piece, so a list such as "(a) trade; (b) security; and
  (c) human rights." stays one sentence instead of four fragments.
"""
from __future__ import annotations

import re

import pysbd
from pysbd.lang.english import English

_TERMINAL_RE = re.compile(r"[.?!…][\"”’'\)\]]*$")
_configured: tuple | None = None


def _configure(prepositive: list[str], number: list[str]) -> None:
    """Add Hansard abbreviations to pysbd's English lists (idempotent, process-wide)."""
    global _configured
    key = (tuple(prepositive), tuple(number))
    if _configured == key:
        return
    a = English.Abbreviation
    for x in prepositive:
        if x not in a.PREPOSITIVE_ABBREVIATIONS:
            a.PREPOSITIVE_ABBREVIATIONS.append(x)
        if x not in a.ABBREVIATIONS:
            a.ABBREVIATIONS.append(x)
    for x in number:
        if x not in a.NUMBER_ABBREVIATIONS:
            a.NUMBER_ABBREVIATIONS.append(x)
        if x not in a.ABBREVIATIONS:
            a.ABBREVIATIONS.append(x)
    _configured = key


def is_terminated(sentence: str) -> bool:
    return bool(_TERMINAL_RE.search(sentence.rstrip()))


def merge_unterminated(pieces: list[str]) -> tuple[list[str], int]:
    """Join each piece lacking terminal punctuation to the next. Returns (sentences, n_merges)."""
    out: list[str] = []
    buf = ""
    for p in pieces:
        buf = f"{buf} {p}" if buf else p
        if is_terminated(buf):
            out.append(buf)
            buf = ""
    if buf:                              # an unterminated last piece stays a sentence
        out.append(buf)
    return out, len(pieces) - len(out)


class SentenceSplitter:
    def __init__(self, seg_params: dict):
        _configure(seg_params.get("prepositive_abbreviations", []), seg_params.get("number_abbreviations", []))
        self._seg = pysbd.Segmenter(language="en", clean=False)
        self.merge = bool(seg_params.get("merge_unterminated", True))

    def split(self, text: str) -> tuple[list[str], int]:
        """Sentences of one entry, paragraph by paragraph, plus the number of merges made."""
        sentences: list[str] = []
        merges = 0
        for para in (text or "").split("\n"):
            pieces = [s.strip() for s in self._seg.segment(para) if s and s.strip()]
            if self.merge:
                pieces, m = merge_unterminated(pieces)
                merges += m
            sentences += pieces
        return sentences, merges
