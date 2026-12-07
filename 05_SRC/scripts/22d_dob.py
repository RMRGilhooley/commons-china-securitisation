"""Stage 22d: dates of birth for the age control (light network; runs on the Mac).

    python 05_SRC/scripts/22d_dob.py

Reads every Member's Wikidata item from 04_Data/Derived/pps/members.csv (stage 22a), downloads all
their date-of-birth statements with precision and rank, and chooses one per Member
(hansard_sec.roles.wiki.choose_dob). Members with no usable Wikidata date take the curated
04_Data/Derived/pps/dob_supplement.csv (Wikipedia text or the Member's own words, quoted with source).
Output 04_Data/Derived/roles/dob.csv: datadotparl_id, dob_point, precision, source, n_values, conflict.
"""
import logging

import pandas as pd

from hansard_sec.config import ROOT, load_params
from hansard_sec.ingest.http import PoliteSession, atomic_write_bytes
from hansard_sec.roles import wiki


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("22d")
    params = load_params()
    der = ROOT / "04_Data" / "Derived"
    mem = pd.read_csv(der / "pps" / "members.csv", dtype=str)
    st = wiki.wikidata_dob(PoliteSession(params["ingest"]["http"]), sorted(mem["wikidata"].dropna().unique()))
    rows = []
    for r in mem.itertuples(index=False):
        c = wiki.choose_dob(st[st["wikidata"] == r.wikidata]) if isinstance(r.wikidata, str) else None
        if c:
            rows.append({"datadotparl_id": r.datadotparl_id, **c, "source": f"wikidata:{r.wikidata}"})
    out = pd.DataFrame(rows)
    sup = pd.read_csv(der / "pps" / "dob_supplement.csv", dtype=str)
    sup = sup[~sup["datadotparl_id"].isin(out["datadotparl_id"])]
    out = pd.concat([out, pd.DataFrame({"datadotparl_id": sup["datadotparl_id"], "dob_point": sup["dob_point"],
                                        "precision": sup["precision"], "n_values": 1, "conflict": False,
                                        "source": "supplement:" + sup["source_url"]})], ignore_index=True)
    out = out.sort_values("datadotparl_id", key=lambda s: s.astype(int))
    atomic_write_bytes(der / "roles" / "dob.csv", out.to_csv(index=False).encode("utf-8"))
    log.info("%d of %d Members have a date of birth; precision %s; conflicts %d",
             len(out), len(mem), out["precision"].value_counts().to_dict(), int(out["conflict"].sum()))


if __name__ == "__main__":
    main()
