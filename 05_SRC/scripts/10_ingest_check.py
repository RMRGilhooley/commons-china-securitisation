"""Check the output of stage 10_ingest (read-only; no network).

    DISS_PROFILE=scrtp python 05_SRC/scripts/10_ingest_check.py            # summary
    DISS_PROFILE=scrtp python 05_SRC/scripts/10_ingest_check.py --diff 3   # + diffs of the 3 weakest pairs

Prints: schema and id checks, records per year and arena, person-id rates, evidence roles and
transcript status, session statuses, unrecognised labels, the correction comparison, and (with
--diff) where the weakest corrected/uncorrected pairs differ, re-parsed from the raw files.
"""
import argparse
import collections
import difflib
import glob
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from hansard_sec.config import load_params, load_paths
from hansard_sec.ingest import SCHEMA, compare, pipeline
from hansard_sec.ingest.people import PeopleIndex

VALID_STATUS = {"corrected", "uncorrected"}


def summary(out: Path) -> pd.DataFrame | None:
    fs = sorted(glob.glob(str(out / "speeches_*.parquet")))
    print("shards:", len(fs), "| schema identical:", all(pq.read_schema(f).equals(SCHEMA) for f in fs))
    cols = ["record_id", "arena", "date", "source", "speaker_role", "person_id", "transcript_status", "nospeaker"]
    df = pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in fs])
    print("rows:", len(df), "| record_id unique:", df.record_id.is_unique, "| dates:", df.date.min(), "to", df.date.max())
    print(df.groupby([df.date.str[:4], "arena"]).size().unstack(fill_value=0).to_string())
    deb = df[(df.arena != "committee_evidence") & ~df.nospeaker]
    print(f"debate speeches with person_id: {100 * deb.person_id.notna().mean():.2f}%")
    ev = df[df.arena == "committee_evidence"]
    mp = ev[ev.speaker_role.isin(compare.MP_ROLES)]
    print("evidence roles:", ev.speaker_role.value_counts().to_dict())
    print(f"evidence MP turns with person_id: {100 * mp.person_id.notna().mean():.2f}% of {len(mp)}")
    print("evidence by source/status:", ev.groupby(["source", "transcript_status"]).size().to_dict())
    bad = ev[~ev.transcript_status.isin(VALID_STATUS)]
    print("INVALID transcript_status values:", len(bad), "(must be 0)")

    st, wb, flags, unrec, unusable = (collections.Counter(), collections.Counter(), collections.Counter(),
                                      collections.Counter(), [])
    for f in sorted(glob.glob(str(out / "coverage_*.json"))):
        with open(f) as fh:
            c = json.load(fh)
        for e in c["oral_evidence"]:
            st[e["status"]] += 1
            unrec.update(e.get("unrecognised_labels") or {})
        for e in c["wayback"]:
            wb[e["status"]] += 1
            flags[e.get("transcript_flag")] += 1
            unrec.update(e.get("unrecognised_labels") or {})
            if e["status"] != "ok":
                unusable.append((e["key"], e["status"], e["versions"]))
    print("API sessions by status:", dict(st))
    print("archive sessions by status:", dict(wb), "| flags:", dict(flags))
    for u in unusable:
        print("   not usable:", u)
    print("top unrecognised labels:", unrec.most_common(10))

    cfs = glob.glob(str(out / "correction_compare_*.csv"))
    if not cfs:
        print("no correction comparisons")
        return None
    cmp = pd.concat(pd.read_csv(f) for f in cfs).sort_values("mp_word_similarity")
    print("correction pairs:", len(cmp))
    print(cmp[["mp_word_similarity", "mp_words_changed_share", "mp_turns_identical_share"]].describe().round(4).to_string())
    print("weakest pairs:")
    print(cmp.head(8)[["key", "corrected_source", "uncorrected_source", "n_mp_turns_corrected",
                       "n_mp_turns_uncorrected", "mp_word_similarity"]].to_string(index=False))
    return cmp


def diff_pairs(params: dict, paths: dict, cmp: pd.DataFrame, n: int) -> None:
    d = pipeline._dirs(paths)
    spec = params["ingest"]["wayback"]
    people = PeopleIndex.from_file(d["index"] / "people.json")
    cm = params["ingest"]["committees"]
    in_scope = {int(c) for c in cm["committee_ids"]}
    cnames = {int(c): v for c, v in cm["committee_ids"].items()}
    with open(d["index"] / "wayback_sessions.json") as fh:
        sessions = {s["key"]: s for s in json.load(fh)["sessions"]}
    for key, csrc, usrc in cmp.head(n)[["key", "corrected_source", "uncorrected_source"]].itertuples(index=False):
        s = sessions[key]
        parsed = {}
        for v in s["candidates"]:
            if v["kind"] in (csrc, usrc) and v["kind"] not in parsed:
                recs, _, _ = pipeline._wb_parse(d, None, spec, s, v, people, in_scope, cnames, [])
                parsed[v["kind"]] = [r for r in (recs or []) if r["speaker_role"] in compare.MP_ROLES]
        a, b = parsed.get(csrc, []), parsed.get(usrc, [])
        print(f"\n=== {key}: corrected={csrc} ({len(a)} MP turns) vs uncorrected={usrc} ({len(b)} MP turns)")
        sm = difflib.SequenceMatcher(None, [r["text"] for r in a], [r["text"] for r in b], autojunk=False)
        shown = 0
        for op, a0, a1, b0, b1 in sm.get_opcodes():
            if op == "equal":
                continue
            print(f"  [{op}] corrected turns {a0}-{a1} / uncorrected turns {b0}-{b1}")
            for r in a[a0:a1][:2]:
                print(f"     C Q{r['q_number']} {r['speaker_label']}: {r['text'][:150]!r}")
            for r in b[b0:b1][:2]:
                print(f"     U Q{r['q_number']} {r['speaker_label']}: {r['text'][:150]!r}")
            shown += 1
            if shown >= 4:
                break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff", type=int, default=0, help="show where the N weakest correction pairs differ")
    args = ap.parse_args()
    params, paths = load_params(), load_paths()
    out = Path(paths["interim"]) / "ingest"
    cmp = summary(out)
    if args.diff and cmp is not None:
        diff_pairs(params, paths, cmp, args.diff)


if __name__ == "__main__":
    main()
