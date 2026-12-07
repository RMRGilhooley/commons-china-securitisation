"""Stage 22c: seat results for the marginality controls (light network; runs on the Mac).

    python 05_SRC/scripts/22c_elections.py

Downloads the Commons Library election results database at the commit pinned in params
(roles.elections), checks its SHA-256, and writes one row per winning candidacy at every general and
by-election from 2010 to the corpus end into 04_Data/Derived/roles/seat_results.csv. See
hansard_sec.roles.elections.
"""
import logging

from hansard_sec.config import ROOT, load_params, load_paths
from hansard_sec.ingest.http import PoliteSession, atomic_write_bytes
from hansard_sec.roles import elections


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("22c")
    params, paths = load_params(), load_paths()
    db = elections.fetch_db(params, paths, PoliteSession(params["ingest"]["http"]))
    res = elections.seat_results(db, params)
    out = ROOT / params["roles"]["elections"]["seat_results"]
    atomic_write_bytes(out, res.to_csv(index=False).encode("utf-8"))
    ge = res[res["is_general"]]
    log.info("%d winning candidacies (%d at general elections, %d at by-elections) -> %s",
             len(res), len(ge), (~res["is_general"]).sum(), out)
    log.info("per general election: %s", ge.groupby(ge["polling_on"].str[:4]).size().to_dict())
    log.info("missing Member id: %d; three-way marginals: %d; Speaker seats: %d",
             res["datadotparl_id"].isna().sum(), res["three_way"].sum(), res["is_speaker"].sum())


if __name__ == "__main__":
    main()
