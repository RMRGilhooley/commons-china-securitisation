"""Stage 22b: build the PPS codebook (robustness only) and validate it (light network; runs on the Mac).

    python 05_SRC/scripts/22b_pps_codebook.py

Downloads the 14 GOV.UK PPS snapshots and the Members API Biography of every Member whose name
appears in them (cached under paths['raw']), then combines snapshots, Wikipedia biography spells,
ministry tables and quote-verified dated events (04_Data/Derived/pps/events_raw/) into 04_Data/Codebook/pps_spells.csv, with the matching in
04_Data/Derived/pps/snapshot_matches.csv and the validation in 06_Outputs/Tables/pps_validation.csv.
See hansard_sec.roles.pps.
"""
import json
import logging

import pandas as pd

from hansard_sec.config import ROOT, load_params, load_paths
from hansard_sec.ingest.http import PoliteSession, atomic_write_bytes
from hansard_sec.roles import members as rm
from hansard_sec.roles import pps
from hansard_sec.roles import pps_events as pe


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("22b")
    params, paths = load_params(), load_paths()
    session = PoliteSession(params["ingest"]["http"])
    der = ROOT / "04_Data" / "Derived" / "pps"
    raw_pps = rm.raw_dir(paths).parent / "pps"
    mem = pd.read_csv(der / "members.csv", dtype=str)

    sources = pps.fetch_sources(params, ROOT, session, raw_pps)
    snapshots = []
    for s in sources:
        f = s["file"]
        names = pps.names_from_govuk_html(json.loads(f.read_text())) if f.suffix == ".json" else pps.names_from_pdf(f)
        snapshots.append({"snapshot_date": s["snapshot_date"], "names": names})
        log.info("snapshot %s: %d names", s["snapshot_date"], len(names))

    wiki = [json.loads(line) for f in sorted(der.glob("wiki_spells*.jsonl")) for line in f.open() if line.strip()]
    ministry = [json.loads(line) for line in (der / "ministry_rows.jsonl").open() if line.strip()]

    # Biographies of every candidate Member (to check who sat on the date and who was a minister)
    mt = pps.Matcher(mem, {})
    def all_candidates(name):
        return {m for c in mt._strategies(name) for m in c}
    cand = {m for s in snapshots for n in s["names"] for m in all_candidates(n)}
    cand |= {m for r in ministry for m in all_candidates(r["pps_name"])}

    # Dated events: re-download each source page (cached) and keep only rows whose quote is found there
    raw_events = pe.load_raw(der)
    events = pe.verify(raw_events, session, rm.raw_dir(paths).parent / "pps_news")
    atomic_write_bytes(ROOT / params["roles"]["pps_events"],
                       "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in events).encode("utf-8"))
    log.info("events: %d rows; quote check %s", len(events),
             pd.Series([r["quote_check"] for r in events]).value_counts().to_dict())
    cand |= {m for r in events if r["quote_check"] == "verified" for m in all_candidates(r["name_as_printed"])}
    log.info("%d candidate Members; fetching Biographies not yet cached", len(cand))
    rm.fetch_biographies(params, paths, sorted(cand))
    bios = {m: json.loads((rm.raw_dir(paths) / f"{m}.json").read_text()) for m in cand}

    snaps, spells, val, ev = pps.build(params, mem, bios, snapshots, wiki, ministry, events)
    atomic_write_bytes(der / "event_matches.csv", ev.to_csv(index=False).encode("utf-8"))
    log.info("event matches: %s", ev["status"].value_counts().to_dict() if not ev.empty else {})
    atomic_write_bytes(der / "snapshot_matches.csv", snaps.to_csv(index=False).encode("utf-8"))
    atomic_write_bytes(ROOT / params["roles"]["pps_spells"], spells.to_csv(index=False).encode("utf-8"))
    tables = ROOT / "06_Outputs" / "Tables"
    atomic_write_bytes(tables / "pps_validation.csv", val.to_csv(index=False).encode("utf-8"))
    log.info("snapshot matches: %s", snaps["status"].value_counts().to_dict())
    log.info("spells: %d (%s)", len(spells), spells["source"].value_counts().to_dict())
    log.info("validation:\n%s", val.to_string(index=False))


if __name__ == "__main__":
    main()
