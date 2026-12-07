"""Stage 20_clean orchestration.

Input   interim/ingest/speeches_<year>.parquet      (stage 10_ingest, all arenas)
        raw/ingest_index/people.json                 (same snapshot as ingest: constituency gazetteer)
Output  interim/clean/entries_<year>.parquet         analysis entries: cleaned text, raw text kept
        interim/clean/clean_<year>.json              attrition by reason and arena, rule counts, audit lists
Summary 06_Outputs/Tables/corpus_flow_clean.csv      all years, for the corpus flow table (appendix);
                                                     a --sample run writes interim/clean/corpus_flow_clean_sample.csv

Shard k = calendar year corpus.start.year + k, as in 10_ingest. A shard whose parquet exists is
skipped (resumable) unless force=True.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .. import manifest
from ..config import ROOT
from ..ingest.http import atomic_write_bytes
from ..ingest.pipeline import n_shards, shard_year
from . import filters
from . import text as textrules

log = logging.getLogger(__name__)
PRODUCER = "05_SRC/scripts/20_clean.py"
ARENAS = ["chamber", "westminster_hall", "committee_evidence"]

KEEP_COLUMNS = [
    "record_id", "arena", "date", "seq", "source", "source_file", "source_version", "source_url",
    "major_heading", "minor_heading", "speaker_name", "speaker_label", "speaker_role", "person_id",
    "datadotparl_id", "id_source", "speakeroffice", "oral_evidence_id", "committee_ids",
    "committee_names", "other_committee_present", "hc_number", "q_number", "source_format",
    "transcript_status", "transcript_flag", "match_status",
]
SCHEMA = pa.schema(
    [(c, pa.int32() if c in ("seq", "q_number") else pa.int64() if c == "oral_evidence_id"
      else pa.bool_() if c == "other_committee_present" else pa.string()) for c in KEEP_COLUMNS]
    + [("text", pa.string()), ("text_raw", pa.string()), ("n_words_raw", pa.int32()), ("n_words", pa.int32())]
)


def _dirs(paths: dict) -> dict[str, Path]:
    return {"in": Path(paths["interim"]) / "ingest", "out": Path(paths["interim"]) / "clean",
            "people": Path(paths["raw"]) / "ingest_index" / "people.json",
            "tables": Path(paths["outputs"]) / "Tables"}


def load_gazetteer(path: Path) -> frozenset[str]:
    with open(path, encoding="utf-8") as f:
        return textrules.gazetteer_from_people(json.load(f))


def clean_records(records: list[dict], params: dict, gazetteer: frozenset[str],
                  roster: filters.Roster | None = None) -> tuple[list[dict], dict]:
    """Apply the record rules and text rules to one year's ingest records."""
    cp = params["clean"]
    min_words = int(params["corpus"]["min_words"])
    keep_roles = frozenset(cp["evidence_keep_roles"])
    n_ex = int(cp["audit_examples"])

    attr = {r: Counter() for r in filters.REASONS}
    n_in = Counter(r["arena"] for r in records)
    rule_counts: Counter = Counter()
    fallbacks: Counter = Counter()
    presiding_labels: Counter = Counter()
    unmatched_offices: Counter = Counter()
    markers_found = markers_resolved = 0
    unresolved_markers: Counter = Counter()
    chair_marker_long: list[dict] = []
    roster_drops: Counter = Counter()
    order_chair_drops: Counter = Counter()
    order_chair_long: list[dict] = []
    petitions: Counter = Counter()
    petition_uncut: list[dict] = []
    roster_long: list[dict] = []
    order_openers: Counter = Counter()
    words = {"raw": Counter(), "clean": Counter()}

    # presiding officers and chair surnames, per sitting file in record order
    by_file: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if r["source"] == "parlparse":
            by_file[r["source_file"]].append(r)
    presiding: dict[str, str | None] = {}
    chair_surname: dict[str, str | None] = {}
    for recs in by_file.values():
        recs.sort(key=lambda r: r["seq"])
        labels, surnames, markers = filters.presiding_flags(recs, roster)
        for r, lab, sn in zip(recs, labels, surnames):
            presiding[r["record_id"]] = lab
            chair_surname[r["record_id"]] = sn
        markers_found += len(markers)
        for m in markers:
            if m["person_id"]:
                markers_resolved += 1
            else:
                unresolved_markers[m["name"]] += 1
        for r in recs:
            off = r.get("speakeroffice")
            if off and re.search(r"speaker|chair", off, re.IGNORECASE) and not filters.is_presiding_label(off):
                unmatched_offices[off] += 1

    out: list[dict] = []
    for r in records:
        lab = presiding.get(r["record_id"])
        reason = filters.drop_reason(r, lab, keep_roles, bool(cp["drop_online_forum"]))
        if reason == "presiding_officer":
            presiding_labels[lab] += 1
            long_ = (r.get("n_words") or 0) >= 100
            ex = {"record_id": r["record_id"], "speaker_name": r.get("speaker_name"), "n_words": r.get("n_words"),
                  "minor_heading": r.get("minor_heading"), "start": (r.get("text") or "")[:120]}
            if lab == "chair_marker" and long_ and len(chair_marker_long) < n_ex:
                chair_marker_long.append(ex)
            if lab == "order_chair":
                order_chair_drops[r.get("speaker_name")] += 1
                if long_ and len(order_chair_long) < n_ex:
                    order_chair_long.append(ex)
            if lab.startswith("roster:"):
                roster_drops[r.get("speaker_name")] += 1
                if long_ and len(roster_long) < n_ex:
                    roster_long.append(ex)
        if reason:
            attr[reason][r["arena"]] += 1
            continue
        raw = r.get("text") or ""
        own = raw
        if (cp.get("drop_petition_text") and r["source"] == "parlparse"
                and textrules.is_petition_record(r.get("major_heading"), r.get("minor_heading"), raw)):
            own, cut = textrules.strip_petition_text(raw)
            petitions["records"] += 1
            if cut:
                petitions["cut"] += 1
                petitions["words_cut"] += cut
            elif len(petition_uncut) < n_ex:
                petition_uncut.append({"record_id": r["record_id"], "start": raw[:120]})
        clean = textrules.clean_text(own, gazetteer, cp["reference_placeholder"],
                                     chair_surname=chair_surname.get(r["record_id"]),
                                     counts=rule_counts, fallbacks=fallbacks)
        nw_raw, nw = textrules.n_words(raw), textrules.n_words(clean)
        if nw < min_words:
            attr["under_min_words"][r["arena"]] += 1
            continue
        if r["source"] == "parlparse" and re.match(r"Order[.!,]", clean):
            order_openers[r.get("speaker_name")] += 1      # a presiding officer the rules missed?
        words["raw"][r["arena"]] += nw_raw
        words["clean"][r["arena"]] += nw
        row = {c: r.get(c) for c in KEEP_COLUMNS}
        row.update(text=clean, text_raw=raw, n_words_raw=nw_raw, n_words=nw)
        out.append(row)

    n_out = Counter(r["arena"] for r in out)
    diag = {
        "n_in": dict(n_in), "n_out": dict(n_out),
        "attrition": {k: dict(v) for k, v in attr.items()},
        "words_kept": {k: dict(v) for k, v in words.items()},
        "text_rules": dict(rule_counts),
        "petitions": dict(petitions),
        "presiding_labels": dict(presiding_labels.most_common()),
        "chair_markers": {"found": markers_found, "resolved": markers_resolved,
                          "unresolved_names": dict(unresolved_markers.most_common(n_ex))},
        "audit": {
            "constituency_fallback": dict(fallbacks.most_common(n_ex)),
            "offices_with_speaker_or_chair_not_dropped": dict(unmatched_offices.most_common(n_ex)),
            "chair_marker_drops_100_words_plus": chair_marker_long,
            "roster_drops_by_speaker": dict(roster_drops.most_common()),
            "roster_drops_100_words_plus": roster_long,
            "kept_speeches_opening_with_order": dict(order_openers.most_common(n_ex)),
            "order_chair_drops_by_speaker": dict(order_chair_drops.most_common(n_ex)),
            "order_chair_drops_100_words_plus": order_chair_long,
            "petition_records_without_petition_text": petition_uncut,
        },
    }
    assert sum(n_in.values()) == sum(n_out.values()) + sum(sum(v.values()) for v in attr.values())
    return out, diag


def _write_parquet(rows: list[dict], path: Path) -> None:
    table = pa.table({f.name: [r.get(f.name) for r in rows] for f in SCHEMA}, schema=SCHEMA)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd")
    atomic_write_bytes(path, buf.getvalue())


def _register(path: Path, note: str, sample: bool) -> None:
    if sample:
        log.info("sample run: not registering %s in MANIFEST.md", path)
        return
    manifest.register(path, PRODUCER, note)


def run_shard(params: dict, paths: dict, k: int, *, sample: bool = False, force: bool = False) -> Path | None:
    year = shard_year(params, k)
    d = _dirs(paths)
    src = d["in"] / f"speeches_{year}.parquet"
    out_parquet = d["out"] / f"entries_{year}.parquet"
    if out_parquet.exists() and not force:
        log.info("shard %d (%d): %s exists, skipping", k, year, out_parquet)
        return out_parquet
    if not src.exists():
        raise FileNotFoundError(f"{src} missing: run stage 10_ingest for {year} first")
    records = pq.read_table(src).to_pylist()
    gazetteer = load_gazetteer(d["people"])
    roster_path = ROOT / params["clean"]["presiding_roster"]
    roster = filters.load_roster(roster_path)
    rows, diag = clean_records(records, params, gazetteer, roster)
    diag.update({"shard": k, "year": year, "input": str(src), "input_sha256": manifest.sha256(src),
                 "people_json_sha256": manifest.sha256(d["people"]), "gazetteer_size": len(gazetteer),
                 "roster_sha256": manifest.sha256(roster_path),
                 "min_words": int(params["corpus"]["min_words"])})
    out_json = d["out"] / f"clean_{year}.json"
    _write_parquet(rows, out_parquet)
    atomic_write_bytes(out_json, json.dumps(diag, indent=1, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    log.info("shard %d (%d): %d of %d records kept %s", k, year, len(rows), len(records), diag["n_out"])
    _register(out_parquet, f"entries {year}: {diag['n_out']}", sample)
    _register(out_json, f"clean diagnostics {year}", sample)
    return out_parquet


def summary(params: dict, paths: dict, *, sample: bool = False) -> Path:
    """Corpus flow table across all years: records in, dropped by reason, records out, per arena."""
    d = _dirs(paths)
    totals: dict[str, Counter] = defaultdict(Counter)
    years = []
    for k in range(n_shards(params)):
        year = shard_year(params, k)
        p = d["out"] / f"clean_{year}.json"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run 20_clean shard {k} first")
        diag = json.loads(p.read_text(encoding="utf-8"))
        years.append(year)
        totals["ingest_records"].update(diag["n_in"])
        for reason, by_arena in diag["attrition"].items():
            totals[f"dropped_{reason}"].update(by_arena)
        totals["entries"].update(diag["n_out"])
        totals["words_raw"].update(diag["words_kept"]["raw"])
        totals["words_clean"].update(diag["words_kept"]["clean"])
    order = ["ingest_records"] + [f"dropped_{r}" for r in filters.REASONS] + ["entries", "words_raw", "words_clean"]
    # A sample table stays beside the sample outputs: Quarto reads 06_Outputs, which is for real results.
    out = d["out"] / "corpus_flow_clean_sample.csv" if sample else d["tables"] / "corpus_flow_clean.csv"
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["step"] + ARENAS + ["total"])
    for step in order:
        c = totals[step]
        w.writerow([step] + [c.get(a, 0) for a in ARENAS] + [sum(c.values())])
    atomic_write_bytes(out, buf.getvalue().encode("utf-8"))
    log.info("summary of %d years written to %s", len(years), out)
    return out
