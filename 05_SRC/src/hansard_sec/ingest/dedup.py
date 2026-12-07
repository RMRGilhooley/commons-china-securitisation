"""Remove evidence sessions that entered the corpus more than once.

Found in the first full run (2026-11-26):
  - joint sessions published in both committees' folders (e.g. HC 686, 2010-11, filed under FAC
    and Defence) appeared once per committee;
  - one session's copies numbered their first question one apart (597 vs 598) and were grouped
    as two sessions.
A session is identified by its date and the text of its first MP questioning turns, which is the
same in every copy of it and differs between sessions. Among copies, the kept one is: a Committees
API session over an archived one, then a complete version, then the usual source preference.
The kept copy records every committee the copies were filed under.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

MP_ROLES = {"chair", "member", "member_also_present", "mp_not_listed"}
N_TURNS = 5          # first MP turns used for the fingerprint
MIN_TURNS = 3        # sessions with fewer MP turns are never treated as duplicates


def fingerprint(records: list[dict]) -> str | None:
    mp = [r for r in records if r["speaker_role"] in MP_ROLES]
    if len(mp) < MIN_TURNS or not records[0].get("date"):
        return None
    norm = [" ".join(re.findall(r"[a-z0-9]+", r["text"].lower())) for r in mp[:N_TURNS]]
    return hashlib.sha1((records[0]["date"] + "\n" + "\n".join(norm)).encode()).hexdigest()


def dedupe(sessions: list[dict]) -> tuple[list[dict], list[tuple[dict, dict]]]:
    """sessions: dicts with 'id', 'source' ('api'|'wayback'), 'rank' (lower is better),
    'complete' (bool) and 'records'. Returns (kept sessions, [(dropped, kept)]). Kept sessions'
    records carry the union of the copies' committees."""
    groups: dict[str, list[dict]] = defaultdict(list)
    singles = []
    for s in sessions:
        fp = fingerprint(s["records"]) if s["records"] else None
        (groups[fp] if fp else singles).append(s)
    kept, dropped = list(singles), []
    for copies in groups.values():
        copies = sorted(copies, key=lambda s: (s["source"] != "api", not s["complete"], s["rank"], str(s["id"])))
        best = copies[0]
        kept.append(best)
        if len(copies) == 1:
            continue
        ids, names = [], []
        for s in copies:
            for r in s["records"][:1]:
                for c in (r.get("committee_ids") or "").split(";"):
                    if c and c not in ids:
                        ids.append(c)
                for n in (r.get("committee_names") or "").split("; "):
                    if n and n not in names:
                        names.append(n)
        for r in best["records"]:
            r["committee_ids"] = ";".join(sorted(ids, key=int)) or None
            r["committee_names"] = "; ".join(names) or None
            if len(ids) > 1:
                r["other_committee_present"] = True
        dropped += [(s, best) for s in copies[1:]]
    return kept, dropped
