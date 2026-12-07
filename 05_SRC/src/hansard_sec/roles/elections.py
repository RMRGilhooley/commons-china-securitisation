"""Seat results for the marginality controls (H3): every winning candidacy, 2010-2025.

Source  House of Commons Library election results database (electionresults.parliament.uk), published as
        SQLite at github.com/ukparliament/psephology-datasette, pinned to one commit (params roles.elections).
        Open Parliament Licence. Candidate level; notional results (old results on new boundaries) dropped.
Raw     raw/elections/psephology.db (SHA-256 checked against params)
Output  04_Data/Derived/roles/seat_results.csv  one row per winning candidacy at a general or by-election.

margin_pp     (first-placed votes - second-placed votes) / all votes cast for candidates x 100
third_gap_pp  (first-placed share - third-placed share) in percentage points; NaN if fewer than three candidates
three_way     third_gap_pp <= params leadscore.covariates.three_way_marginal_pp
The Speaker's seat is kept with is_speaker = True (the main parties do not stand against the Speaker).
Members are identified by the database's MNIS id, which is the Members API id (datadotparl_id).
"""
from __future__ import annotations

import hashlib
import logging
import sqlite3
from pathlib import Path

import pandas as pd

from ..ingest.http import PoliteSession, atomic_write_bytes

log = logging.getLogger(__name__)

QUERY = """
select m.mnis_id as datadotparl_id, e.id as election_id, e.polling_on, e.general_election_id is not null as is_general,
       ca.name as constituency, ca.geographic_code as gss, e.valid_vote_count,
       k.result_position, k.vote_count, k.is_standing_as_commons_speaker as speaker, k.is_winning_candidacy as won
from candidacies k join elections e on k.election_id = e.id
join constituency_groups cg on e.constituency_group_id = cg.id
left join constituency_areas ca on cg.constituency_area_id = ca.id
left join members m on k.member_id = m.id
where k.is_notional = 0 and e.is_notional = 0 and e.polling_on between ? and ?
"""


def fetch_db(params: dict, paths: dict, session: PoliteSession) -> Path:
    cfg = params["roles"]["elections"]
    out = Path(paths["raw"]) / "elections" / "psephology.db"
    if not out.exists():
        r = session.get(cfg["url"].format(commit=cfg["commit"]))
        atomic_write_bytes(out, r.content)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    if cfg.get("sha256") and sha != cfg["sha256"]:
        raise RuntimeError(f"{out}: SHA-256 {sha} does not match params roles.elections.sha256")
    return out


def seat_results(db: Path, params: dict, start: str = "2010-01-01", end: str | None = None) -> pd.DataFrame:
    end = end or params["corpus"]["end"]
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
        k = pd.read_sql_query(QUERY, c, params=(start, end))
    thr = float(params["leadscore"]["covariates"]["three_way_marginal_pp"])
    rows = []
    for eid, g in k.groupby("election_id"):
        g = g.sort_values("result_position")
        w = g[g["won"] == 1]
        if len(w) != 1:
            log.warning("election %s: %d winners; skipped", eid, len(w))
            continue
        w = w.iloc[0]
        tot = g["vote_count"].sum()
        v = g["vote_count"].tolist() + [None, None]
        third = (v[0] - v[2]) / tot * 100 if v[2] is not None else float("nan")
        rows.append({"datadotparl_id": str(int(w["datadotparl_id"])) if pd.notna(w["datadotparl_id"]) else None,
                     "polling_on": w["polling_on"], "is_general": bool(w["is_general"]),
                     "constituency": w["constituency"], "gss": w["gss"], "n_candidates": len(g),
                     "votes_cast": int(tot), "valid_vote_count": w["valid_vote_count"],
                     "margin_pp": round((v[0] - v[1]) / tot * 100, 4) if v[1] is not None else float("nan"),
                     "third_gap_pp": round(third, 4), "three_way": bool(third <= thr) if third == third else False,
                     "is_speaker": bool(w["speaker"])})
    return pd.DataFrame(rows).sort_values(["polling_on", "constituency"]).reset_index(drop=True)
