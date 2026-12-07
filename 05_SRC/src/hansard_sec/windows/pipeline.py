"""Stage 25_window orchestration.

Input   interim/clean/entries_<year>.parquet        (stage 20_clean)
Output  interim/windows/windows_<year>.parquet      one row per window
        interim/windows/windows_<year>.json         counts, sentence-length audit
Summary 06_Outputs/Tables/windows_summary.csv       all years, per arena;
                                                    a --sample run writes interim/windows/windows_summary_sample.csv

Methodology: each entry e of n_e sentences gives max(1, n_e - 2) windows of 3 sentences at stride 1
(windowing.sentences, windowing.stride); an entry of fewer than 3 sentences is one window. Each
window has weight 1/K, K = the number of windows of its entry, so every entry weighs 1 in total.

Shard k = calendar year corpus.start.year + k. A shard whose parquet exists is skipped unless force=True.
"""
from __future__ import annotations

import csv
import io
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .. import manifest
from ..ingest.http import atomic_write_bytes
from ..ingest.pipeline import n_shards, shard_year
from .sentences import SentenceSplitter

log = logging.getLogger(__name__)
PRODUCER = "05_SRC/scripts/25_window.py"
ARENAS = ["chamber", "westminster_hall", "committee_evidence"]
ENTRY_COLUMNS = ["record_id", "date", "arena", "source", "person_id", "speaker_role"]

SCHEMA = pa.schema([
    ("window_id", pa.string()), ("record_id", pa.string()), ("date", pa.string()), ("arena", pa.string()),
    ("source", pa.string()), ("person_id", pa.string()), ("speaker_role", pa.string()),
    ("win_idx", pa.int32()), ("n_windows", pa.int32()), ("weight", pa.float64()),
    ("n_sentences_entry", pa.int32()), ("text", pa.string()), ("n_words", pa.int32()),
])


def windows_for(sentences: list[str], size: int, stride: int) -> list[list[str]]:
    """Sliding windows of `size` sentences moving `stride` sentences; a short entry is one window."""
    if len(sentences) <= size:
        return [sentences] if sentences else []
    return [sentences[i:i + size] for i in range(0, len(sentences) - size + 1, stride)]


def window_records(entries: list[dict], params: dict, splitter: SentenceSplitter) -> tuple[list[dict], dict]:
    w = params["windowing"]
    size, stride = int(w["sentences"]), int(w["stride"])
    if w["weight"] != "reciprocal_entry_windows":
        raise ValueError(f"unsupported windowing.weight {w['weight']!r}")
    long_words = int(w["segmenter"]["audit_sentence_words"])
    n_ex = int(w["segmenter"]["audit_examples"])

    rows: list[dict] = []
    n_entries, n_windows, n_sent, short_entries, merges = Counter(), Counter(), Counter(), Counter(), Counter()
    empty: list[str] = []
    long_sent: list[dict] = []
    k_hist: Counter = Counter()
    for e in entries:
        sents, m = splitter.split(e["text"])
        a = e["arena"]
        n_entries[a] += 1
        n_sent[a] += len(sents)
        merges[a] += m
        if len(sents) < size:
            short_entries[a] += 1
        for s in sents:
            nw = len(s.split())
            if nw >= long_words and len(long_sent) < n_ex:
                long_sent.append({"record_id": e["record_id"], "n_words": nw, "start": s[:160]})
        wins = windows_for(sents, size, stride)
        if not wins:
            empty.append(e["record_id"])
            continue
        k = len(wins)
        k_hist[min(k, 50)] += 1
        for i, ws in enumerate(wins):
            text = " ".join(ws)
            row = {c: e.get(c) for c in ENTRY_COLUMNS}
            row.update(window_id=f"{e['record_id']}#{i}", win_idx=i, n_windows=k, weight=1.0 / k,
                       n_sentences_entry=len(sents), text=text, n_words=len(text.split()))
            rows.append(row)
            n_windows[a] += 1
    total_weight = sum(r["weight"] for r in rows)
    assert abs(total_weight - (len(entries) - len(empty))) < 1e-6 * max(1, len(entries))
    diag = {
        "n_entries": dict(n_entries), "n_windows": dict(n_windows), "n_sentences": dict(n_sent),
        "entries_under_window_size": dict(short_entries), "unterminated_merges": dict(merges),
        "entries_without_sentences": empty[:n_ex], "n_entries_without_sentences": len(empty),
        "windows_per_entry_hist": {str(k): v for k, v in sorted(k_hist.items())},
        "audit": {f"sentences_{long_words}_words_plus": long_sent},
        "total_weight": total_weight,
    }
    return rows, diag


def _dirs(paths: dict) -> dict[str, Path]:
    return {"in": Path(paths["interim"]) / "clean", "out": Path(paths["interim"]) / "windows",
            "tables": Path(paths["outputs"]) / "Tables"}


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
    src = d["in"] / f"entries_{year}.parquet"
    out_parquet = d["out"] / f"windows_{year}.parquet"
    if out_parquet.exists() and not force:
        log.info("shard %d (%d): %s exists, skipping", k, year, out_parquet)
        return out_parquet
    if not src.exists():
        raise FileNotFoundError(f"{src} missing: run stage 20_clean for {year} first")
    entries = pq.read_table(src, columns=ENTRY_COLUMNS + ["text"]).to_pylist()
    splitter = SentenceSplitter(params["windowing"]["segmenter"])
    rows, diag = window_records(entries, params, splitter)
    import pysbd
    diag.update({"shard": k, "year": year, "input": str(src), "input_sha256": manifest.sha256(src),
                 "pysbd_version": pysbd.__version__, "windowing": params["windowing"]})
    out_json = d["out"] / f"windows_{year}.json"
    _write_parquet(rows, out_parquet)
    atomic_write_bytes(out_json, json.dumps(diag, indent=1, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    log.info("shard %d (%d): %d windows from %d entries %s", k, year, len(rows), len(entries), diag["n_windows"])
    _register(out_parquet, f"windows {year}: {diag['n_windows']}", sample)
    _register(out_json, f"window diagnostics {year}", sample)
    return out_parquet


def summary(params: dict, paths: dict, *, sample: bool = False) -> Path:
    """Entries, sentences and windows per arena across all years."""
    d = _dirs(paths)
    tot: dict[str, Counter] = defaultdict(Counter)
    for k in range(n_shards(params)):
        p = d["out"] / f"windows_{shard_year(params, k)}.json"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run 25_window shard {k} first")
        diag = json.loads(p.read_text(encoding="utf-8"))
        for key in ("n_entries", "n_sentences", "entries_under_window_size", "unterminated_merges", "n_windows"):
            tot[key].update(diag[key])
    out = d["out"] / "windows_summary_sample.csv" if sample else d["tables"] / "windows_summary.csv"
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator="\n")
    wr.writerow(["step"] + ARENAS + ["total"])
    for key in ("n_entries", "n_sentences", "entries_under_window_size", "unterminated_merges", "n_windows"):
        c = tot[key]
        wr.writerow([key] + [c.get(a, 0) for a in ARENAS] + [sum(c.values())])
    atomic_write_bytes(out, buf.getvalue().encode("utf-8"))
    log.info("summary written to %s", out)
    return out
