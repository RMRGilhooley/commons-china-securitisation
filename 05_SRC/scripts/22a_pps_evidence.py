"""Stage 22a: gather PPS evidence and dates of birth (light network; runs on the Mac).

    python 05_SRC/scripts/22a_pps_evidence.py

Writes to 04_Data/Derived/pps/: members.csv (every Commons Member in the corpus period, with
Wikidata item, Wikipedia article and date of birth), evidence.jsonl (PPS infobox entries and
sentences per article, with revision IDs) and ministry_sections.json (the PPS sections of the
Truss, Sunak and Starmer ministry articles). See hansard_sec.roles.wiki.
"""
import json
import logging

import pandas as pd

from hansard_sec.config import ROOT, load_params
from hansard_sec.ingest.http import PoliteSession, atomic_write_bytes
from hansard_sec.roles import wiki


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("22a")
    params = load_params()
    s = PoliteSession(params["ingest"]["http"])
    out = ROOT / "04_Data" / "Derived" / "pps"
    members = wiki.commons_members(s, "2010-05-06", params["corpus"]["end"])
    extra = sorted(wiki.wikidata_commons_ids(s) - set(members["datadotparl_id"]), key=int)
    log.info("%d Commons Members from the Members API; %d more from Wikidata (now in the Lords)", len(members), len(extra))
    members = pd.concat([members.assign(source="members_api"),
                         pd.DataFrame({"datadotparl_id": extra, "source": "wikidata"})], ignore_index=True)
    links = wiki.wikidata_links(s, members["datadotparl_id"].tolist())
    members = members.merge(links, on="datadotparl_id", how="left")
    members["name_display"] = members["name_display"].fillna(members["name_wikidata"])
    log.info("%d with a Wikipedia article, %d with a date of birth",
             members["article"].notna().sum(), members["dob"].notna().sum())
    # Evidence already extracted (and used by the extraction agents) is never refetched, so every
    # spell keeps the article revision it quotes. Only Members not processed before are fetched.
    done = set()
    if (out / "members.csv").exists():
        done = set(pd.read_csv(out / "members.csv", dtype=str)["datadotparl_id"])
    todo = members[~members["datadotparl_id"].isin(done)]
    evidence_file = "evidence.jsonl" if not done else "evidence_extra.jsonl"
    log.info("%d Members not processed before -> %s", len(todo), evidence_file)
    titles = {a.rsplit("/wiki/", 1)[-1].replace("_", " "): i
              for i, a in zip(todo["datadotparl_id"], todo["article"]) if isinstance(a, str)}
    from urllib.parse import unquote
    titles = {unquote(t): i for t, i in titles.items()}
    pages = wiki.fetch_wikitext(s, list(titles))
    lines, n_with = [], 0
    for t, i in titles.items():
        p = pages.get(t)
        if p is None:
            continue
        ev = wiki.extract_evidence(p["wikitext"])
        if ev["infobox"] or ev["sentences"]:
            n_with += 1
            name = members.loc[members["datadotparl_id"] == i, "name_display"].iloc[0]
            lines.append(json.dumps({"datadotparl_id": i, "name": name, "article": p["title"],
                                     "revid": p["revid"], **ev}, ensure_ascii=False))
    log.info("%d of %d articles fetched; %d mention a PPS role", len(pages), len(titles), n_with)
    if not (out / "ministry_sections.json").exists():
        sections = {page: wiki.section_wikitext(s, page) for page in ["Truss ministry", "Sunak ministry", "Starmer ministry"]}
        atomic_write_bytes(out / "ministry_sections.json", json.dumps(sections, ensure_ascii=False, indent=1).encode("utf-8"))
    atomic_write_bytes(out / "members.csv", members.to_csv(index=False).encode("utf-8"))
    atomic_write_bytes(out / evidence_file, ("\n".join(lines) + "\n").encode("utf-8"))
    log.info("written to %s (%d requests)", out, s.n_requests)


if __name__ == "__main__":
    main()
