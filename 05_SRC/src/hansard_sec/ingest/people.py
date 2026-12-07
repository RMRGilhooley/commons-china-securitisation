"""ID resolution from ParlParse people.json (ID mapping only; no roles or offices).

- Debate XML before ~2015 tags speakers with a *membership* id (uk.org.publicwhip/member/N);
  later files use a *person* id (uk.org.publicwhip/person/N). Both resolve to a person id.
- Each person may carry the official Parliament id (scheme "datadotparl_id"), kept for later joins.
  A few people.json entries lack it; `04_Data/Codebook/datadotparl_supplement.csv` supplies those,
  each checked against the Members API. A supplied id never overrides one in people.json.
- Some person ids are retired duplicates ({"id": ..., "redirect": ...}); every id returned here is
  the current one, so a Member has one person id across the corpus.
- Committee transcripts name MPs in plain text; `match_mp` resolves a name to a person id among
  people holding a Commons seat on that date, and refuses to guess when two people fit.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from .names import name_tokens

MEMBER_PREFIX = "uk.org.publicwhip/member/"
PERSON_PREFIX = "uk.org.publicwhip/person/"
COMMONS_POST_PREFIX = "uk.org.publicwhip/cons/"


class PeopleIndex:
    def __init__(self, data: dict, extra_datadotparl: dict[str, str] | None = None):
        self.member_to_person: dict[str, str] = {}
        self.datadotparl: dict[str, str] = {}
        self.redirect: dict[str, str] = {p["id"]: p["redirect"] for p in data.get("persons", []) if p.get("redirect")}
        self.commons_spells: dict[str, list[tuple[str, str]]] = defaultdict(list)
        # person -> name variants as (given tokens, family tokens); a family name may be
        # several tokens ("Duncan Smith") and must be matched in full.
        self.names: dict[str, list[tuple[tuple[str, ...], tuple[str, ...]]]] = defaultdict(list)
        # person -> unsplit alternate names ({"name": "Martin Docherty-Hughes"}). Without a
        # given/family split these are used for exact / first+last matches only, never surname-only.
        self.full_names: dict[str, list[tuple[str, ...]]] = defaultdict(list)

        for m in data.get("memberships", []):
            mid, pid = m.get("id"), m.get("person_id")
            if mid and pid:
                self.member_to_person[mid] = pid
            if pid and str(m.get("post_id", "")).startswith(COMMONS_POST_PREFIX):
                start = m.get("start_date") or "0000-00-00"
                end = m.get("end_date") or "9999-12-31"
                self.commons_spells[pid].append((start, end))

        for p in data.get("persons", []):
            pid = p["id"]
            for ident in p.get("identifiers", []):
                if ident.get("scheme") == "datadotparl_id":
                    self.datadotparl[pid] = str(ident["identifier"])
            for n in p.get("other_names", []):
                given, family = n.get("given_name"), n.get("family_name")
                if not family:
                    full = tuple(name_tokens(n["name"])) if n.get("name") else ()
                    if len(full) >= 2 and full not in self.full_names[pid]:
                        self.full_names[pid].append(full)
                    continue            # peerage-only names ("Baroness X") are not Commons names
                fam = tuple(name_tokens(family))
                giv = tuple(name_tokens(given)) if given else ()
                variant = (giv, fam)
                if fam and variant not in self.names[pid]:
                    self.names[pid].append(variant)

        for pid, ddp in (extra_datadotparl or {}).items():
            pid = self.canonical(pid)
            have = self.datadotparl.get(pid)
            if have is not None and have != str(ddp):
                raise ValueError(f"{pid}: supplement gives datadotparl_id {ddp}, people.json has {have}")
            self.datadotparl.setdefault(pid, str(ddp))

    def canonical(self, pid: str) -> str:
        """Follow people.json redirects to the current person id."""
        seen = {pid}
        while pid in self.redirect:
            pid = self.redirect[pid]
            if pid in seen:
                raise ValueError(f"redirect loop at {pid}")
            seen.add(pid)
        return pid

    @classmethod
    def from_file(cls, path: Path, supplement: Path | None = None) -> PeopleIndex:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        extra = None
        if supplement is not None:
            with open(supplement, encoding="utf-8", newline="") as f:
                extra = {r["person_id"]: r["datadotparl_id"] for r in csv.DictReader(f)}
        return cls(data, extra)

    # ---- debates -------------------------------------------------------------------------
    def resolve_speaker(self, person_attr: str | None, speakerid_attr: str | None) -> tuple[str | None, str]:
        """Return (person_id, id_source) for a <speech> element's attributes."""
        if person_attr and person_attr.startswith(PERSON_PREFIX):
            return self.canonical(person_attr), "person_id"
        if speakerid_attr and speakerid_attr.startswith(MEMBER_PREFIX):
            pid = self.member_to_person.get(speakerid_attr)
            return (self.canonical(pid), "member_id") if pid else (None, "member_id_unmapped")
        if speakerid_attr and speakerid_attr.startswith(PERSON_PREFIX):
            return self.canonical(speakerid_attr), "person_id"
        if person_attr or speakerid_attr:
            return None, "unknown"
        return None, "none"

    # ---- committee transcripts -----------------------------------------------------------
    def sitting_mps(self, date: str) -> list[str]:
        return [pid for pid, spells in self.commons_spells.items()
                if any(s <= date <= e for s, e in spells)]

    def match_mp(self, name: str, date: str) -> tuple[str | None, str]:
        """Resolve a full printed name (e.g. 'Mr Frank Roy') to a person id among MPs sitting on
        `date`. Returns (person_id or None, status)."""
        toks = name_tokens(name)
        if not toks:
            return None, "no_name"
        exact, given_ok, family_only = [], [], []
        for pid in self.sitting_mps(date):
            best = 0   # 3 exact, 2 family + first given name, 1 family only; best over name variants
            for giv, fam in self.names.get(pid, []):
                n = len(fam)
                if len(toks) < n or tuple(toks[-n:]) != fam:
                    continue                     # the whole family name must match
                lg = tuple(toks[:-n])
                if lg == giv:
                    best = 3
                    break
                best = max(best, 2 if (lg and giv and lg[0] == giv[0]) else 1)
            if best < 3:
                for full in self.full_names.get(pid, []):
                    if tuple(toks) == full:
                        best = 3
                        break
                    if len(toks) >= 2 and toks[0] == full[0] and toks[-1] == full[-1]:
                        best = max(best, 2)
            if best == 3:
                exact.append(pid)
            elif best == 2:
                given_ok.append(pid)
            elif best == 1:
                family_only.append(pid)
        for bucket, status in ((exact, "exact"), (given_ok, "given_and_family")):
            uniq = sorted(set(bucket))
            if len(uniq) == 1:
                return uniq[0], status
            if len(uniq) > 1:
                return None, f"ambiguous_{status}"
        uniq = sorted(set(family_only))
        if len(uniq) == 1:
            return uniq[0], "family_only"
        return None, "ambiguous_family" if uniq else "not_found"
