"""How much does correction change what MPs said? Corrected vs uncorrected versions of one session.

Question numbers differ between versions (they are renumbered on correction), so turns are
aligned by their text, not by Q number. Only MPs' questioning turns are compared, because only
those enter the corpus. An embedding-level comparison belongs after stage 30_embed.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

MP_ROLES = {"chair", "member", "member_also_present", "mp_not_listed"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:['’][a-z]+)?", text.lower().replace("’", "'"))


def compare_versions(corrected: list[dict], uncorrected: list[dict]) -> dict:
    a = [r for r in corrected if r["speaker_role"] in MP_ROLES]
    b = [r for r in uncorrected if r["speaker_role"] in MP_ROLES]
    ta, tb = [_tokens(r["text"]) for r in a], [_tokens(r["text"]) for r in b]
    flat_a = [t for ts in ta for t in ts]
    flat_b = [t for ts in tb for t in ts]
    sm = SequenceMatcher(None, flat_a, flat_b, autojunk=False)
    matched = sum(bl.size for bl in sm.get_matching_blocks())
    # turn alignment: a turn is "identical" if its token list appears unchanged in the other version
    keys_a = [" ".join(t) for t in ta]
    keys_b = [" ".join(t) for t in tb]
    tm = SequenceMatcher(None, keys_a, keys_b, autojunk=False)
    identical = sum(bl.size for bl in tm.get_matching_blocks())
    n = max(len(flat_a), len(flat_b)) or 1
    return {
        "n_mp_turns_corrected": len(a), "n_mp_turns_uncorrected": len(b),
        "n_mp_words_corrected": len(flat_a), "n_mp_words_uncorrected": len(flat_b),
        "mp_word_similarity": round(sm.ratio(), 6),          # 2*matches / (len_a + len_b)
        "mp_words_changed_share": round(1 - matched / n, 6),
        "mp_turns_identical_share": round(identical / (max(len(a), len(b)) or 1), 6),
        "same_speaker_sequence": [r["speaker_role"] for r in a] == [r["speaker_role"] for r in b],
    }
