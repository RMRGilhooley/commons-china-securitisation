"""Members API biographies -> dated spells (posts, committees, party, Commons membership).

Raw    raw/members_api/<datadotparl_id>.json          (one Biography response per Member; resumable)
Output derived/roles/spells.parquet                     (one row per dated spell; registered)

Kinds: government_post, opposition_post, committee, party, commons. Dates are ISO strings
(YYYY-MM-DD); an empty end means the spell was ongoing when the record was fetched.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

import pandas as pd

from ..ingest.http import PoliteSession, atomic_write_bytes

log = logging.getLogger(__name__)
KINDS = {"governmentPosts": "government_post", "oppositionPosts": "opposition_post",
         "committeeMemberships": "committee", "partyAffiliations": "party", "houseMemberships": "commons"}


def raw_dir(paths: dict) -> Path:
    return Path(paths["raw"]) / "members_api"


def fetch_biographies(params: dict, paths: dict, ids: list[str], *, force: bool = False) -> int:
    """Download the Biography of each Member not yet on disk. Returns the number downloaded."""
    url = params["roles"]["members_api"]["biography"]
    session = PoliteSession(params["ingest"]["http"])
    d, n = raw_dir(paths), 0
    for i, mid in enumerate(sorted(set(ids), key=int)):
        out = d / f"{mid}.json"
        if out.exists() and not force:
            continue
        data = session.get_json(url.format(id=mid), allow_404=True)
        if data is None:
            log.warning("Member %s: no Biography (404)", mid)
            data = {"value": None, "missing": True}
        atomic_write_bytes(out, json.dumps(data, ensure_ascii=False).encode("utf-8"))
        n += 1
        if n % 100 == 0:
            log.info("fetched %d biographies (%d of %d checked)", n, i + 1, len(ids))
    return n


def _day(s: str | None) -> str | None:
    return s[:10] if s else None


def parse_biography(mid: str, data: dict, whip_patterns: list[str], sha: str = "") -> list[dict]:
    v = data.get("value") or {}
    whip = re.compile("|".join(re.escape(p) for p in whip_patterns), re.I) if whip_patterns else None
    rows = []
    for key, kind in KINDS.items():
        for x in v.get(key) or []:
            if kind == "commons" and x.get("house") != 1:
                continue
            if kind == "committee" and x.get("house") not in (1, None):
                continue
            rows.append({"datadotparl_id": str(mid), "kind": kind, "name": x.get("name") or "",
                         "start": _day(x.get("startDate")), "end": _day(x.get("endDate")),
                         "whip": bool(kind == "government_post" and whip and whip.search(x.get("name") or "")),
                         "source_sha256": sha})
    return rows


def build_spells(params: dict, paths: dict, ids: list[str]) -> pd.DataFrame:
    rows, missing = [], []
    for mid in sorted(set(ids), key=int):
        f = raw_dir(paths) / f"{mid}.json"
        if not f.exists():
            missing.append(mid)
            continue
        b = f.read_bytes()
        rows += parse_biography(mid, json.loads(b), params["roles"]["whip_patterns"],
                                hashlib.sha256(b).hexdigest()[:16])
    if missing:
        log.warning("%d Members have no downloaded Biography: %s", len(missing), missing[:10])
    cols = ["datadotparl_id", "kind", "name", "start", "end", "whip", "source_sha256"]
    return pd.DataFrame(rows, columns=cols)
