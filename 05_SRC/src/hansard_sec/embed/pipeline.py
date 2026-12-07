"""Stage 30_embed orchestration.

Input   interim/windows/windows_<year>.parquet                 (stage 25_window), in file order
Output  embeddings/<year>/chunk_<c>.npy        float16 (n, 4096), L2-normalised, rows in window order
        embeddings/<year>/chunk_<c>_ids.parquet window_id of each row
        embeddings/<year>/chunk_<c>.json        completion marker: hashes, truncations, timing, encoder
        embeddings/<year>/embed_<year>.json     per-year record, written once every chunk exists
        embeddings/phrases/phrases.parquet      retrieval phrases and axis anchors, float32
        embeddings/embed_audit.json             all years: every window once, norms, truncations

Shard k = calendar year corpus.start.year + k. Chunk c = rows [c*S, (c+1)*S) of the year's windows
in file order (S = embedding.chunk_size), so the chunk grid is fixed by the input. A chunk is done when
its marker exists; the marker also records the input's SHA-256 and the hash of the chunk's
window_ids, and a chunk whose marker disagrees with the current input stops the run (stale output).

Within a chunk, windows are sorted by token length (longest first, ties by position) only to batch
efficiently; vectors are written back in window order. Batching is a pure function of the input and
embedding.batch_size / max_batch_tokens, so a re-run reproduces the same batches.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .. import manifest
from ..config import ROOT
from ..ingest.http import atomic_write_bytes
from ..ingest.pipeline import n_shards, shard_year

log = logging.getLogger(__name__)
PRODUCER = "05_SRC/scripts/30_embed.py"
PHRASES_FILE = ROOT / "config" / "phrases.yaml"


# --- Core: batching, normalisation, storage --------------------------------------------------

def make_batches(lengths_desc: list[int], batch_size: int, max_batch_tokens: int) -> list[tuple[int, int]]:
    """Split a list of token lengths sorted longest first into [start, end) batches.

    A batch holds at most batch_size texts and at most max_batch_tokens padded tokens
    (count x the first, longest, length). A single text longer than the budget is a batch alone."""
    out, i, n = [], 0, len(lengths_desc)
    while i < n:
        longest = max(1, lengths_desc[i])
        take = max(1, min(batch_size, max_batch_tokens // longest, n - i))
        out.append((i, i + take))
        i += take
    return out


def normalise(v: np.ndarray, tol: float) -> np.ndarray:
    """L2-normalise rows in float32; fail on zero, non-finite or badly normalised rows."""
    v = np.asarray(v, dtype=np.float32)
    if not np.isfinite(v).all():
        raise FloatingPointError("non-finite values in encoder output")
    norms = np.linalg.norm(v, axis=1)
    if (norms == 0).any():
        raise FloatingPointError("zero vector in encoder output")
    u = v / norms[:, None]
    dev = float(np.abs(np.linalg.norm(u, axis=1) - 1).max()) if len(u) else 0.0
    if dev > tol:
        raise FloatingPointError(f"max |norm - 1| = {dev:.2e} after normalisation (tolerance {tol})")
    return u


def stored_norm_dev(v: np.ndarray) -> float:
    return float(np.abs(np.linalg.norm(v.astype(np.float32), axis=1) - 1).max()) if len(v) else 0.0


def to_storage(u: np.ndarray, e: dict) -> np.ndarray:
    s = u.astype(np.dtype(e["storage_dtype"]))
    dev = stored_norm_dev(s)
    if not np.isfinite(s).all() or dev > float(e["norm_tol_stored"]):
        raise FloatingPointError(f"stored vectors: max |norm - 1| = {dev:.2e} (tolerance {e['norm_tol_stored']})")
    return s


def embed_texts(encoder, texts: list[str], e: dict, *, batch_size: int | None = None,
                max_batch_tokens: int | None = None) -> tuple[np.ndarray, list[int], dict]:
    """Embed texts; return (normalised float32 vectors in input order, untruncated token lengths, stats)."""
    n = len(texts)
    max_len = int(e["max_length"])
    lengths = encoder.token_lengths(texts)
    eff = [min(x, max_len) for x in lengths]
    order = sorted(range(n), key=lambda i: (-eff[i], i))
    batches = make_batches([eff[i] for i in order], int(batch_size or e["batch_size"]),
                           int(max_batch_tokens or e["max_batch_tokens"]))
    out = np.empty((n, encoder.dim), dtype=np.float32)
    t0 = time.perf_counter()
    for a, b in batches:
        idx = order[a:b]
        out[idx] = encoder.embed_batch([texts[i] for i in idx])
    secs = time.perf_counter() - t0
    u = normalise(out, float(e["norm_tol_float32"]))
    stats = {"n": n, "n_batches": len(batches), "seconds": round(secs, 3),
             "windows_per_s": round(n / secs, 2) if secs > 0 else None,
             "tokens": int(sum(eff)), "padded_tokens": int(sum((b - a) * eff[order[a]] for a, b in batches)),
             "max_tokens": int(max(lengths, default=0))}
    return u, lengths, stats


# --- Files -----------------------------------------------------------------------------------

def _dirs(paths: dict) -> dict[str, Path]:
    return {"in": Path(paths["interim"]) / "windows", "out": Path(paths["embeddings"])}


def _ids_hash(ids: list[str]) -> str:
    import hashlib
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr, allow_pickle=False)
    os.replace(tmp, path)


def _write_ids(path: Path, ids: list[str]) -> None:
    buf = io.BytesIO()
    pq.write_table(pa.table({"window_id": pa.array(ids, pa.string())}), buf, compression="zstd")
    atomic_write_bytes(path, buf.getvalue())


def _json(path: Path, obj: dict) -> None:
    atomic_write_bytes(path, json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def _register(path: Path, note: str, sample: bool) -> None:
    if sample:
        log.info("sample run: not registering %s in MANIFEST.md", path)
        return
    manifest.register(path, PRODUCER, note)


def chunk_paths(year_dir: Path, c: int) -> dict[str, Path]:
    stem = f"chunk_{c:04d}"
    return {"npy": year_dir / f"{stem}.npy", "ids": year_dir / f"{stem}_ids.parquet",
            "marker": year_dir / f"{stem}.json"}


def read_windows(params: dict, paths: dict, year: int) -> tuple[Path, list[str], list[str]]:
    src = _dirs(paths)["in"] / f"windows_{year}.parquet"
    if not src.exists():
        raise FileNotFoundError(f"{src} missing: run stage 25_window for {year} first")
    t = pq.read_table(src, columns=["window_id", "text"])
    ids, texts = t.column("window_id").to_pylist(), t.column("text").to_pylist()
    if len(set(ids)) != len(ids):
        raise ValueError(f"{src}: window_id is not unique")
    return src, ids, texts


# --- Shard (one year) ------------------------------------------------------------------------

EncoderFactory = Callable[[], object]


def run_shard(params: dict, paths: dict, k: int, make_encoder: EncoderFactory, *, sample: bool = False,
              force: bool = False, max_chunks: int | None = None) -> Path | None:
    """Embed one year chunk by chunk, skipping finished chunks. Returns the year record once complete.

    make_encoder is called only if some chunk still needs embedding (so a finished year loads no model).
    max_chunks stops after that many newly embedded chunks (for a time-limited job)."""
    e = params["embedding"]
    year = shard_year(params, k)
    src, ids, texts = read_windows(params, paths, year)
    input_sha = manifest.sha256(src)
    S = int(e["chunk_size"])
    n_chunks = (len(ids) + S - 1) // S
    ydir = _dirs(paths)["out"] / str(year)
    encoder, done_now = None, 0

    for c in range(n_chunks):
        cids, ctexts = ids[c * S:(c + 1) * S], texts[c * S:(c + 1) * S]
        cp = chunk_paths(ydir, c)
        if cp["marker"].exists() and not force:
            m = json.loads(cp["marker"].read_text())
            if m["input_sha256"] != input_sha or m["ids_sha256"] != _ids_hash(cids):
                raise RuntimeError(f"{cp['marker']} was made from a different {src.name}; "
                                   "the windows changed since. Re-run this year with --force.")
            continue
        if max_chunks is not None and done_now >= max_chunks:
            log.info("year %d: stopping after %d new chunks (--max-chunks)", year, done_now)
            return None
        if encoder is None:
            encoder = make_encoder()
        u, lengths, stats = embed_texts(encoder, ctexts, e)
        vec = to_storage(u, e)
        max_len = int(e["max_length"])
        truncated = [{"window_id": w, "tokens": n} for w, n in zip(cids, lengths, strict=True) if n > max_len]
        _save_npy(cp["npy"], vec)
        _write_ids(cp["ids"], cids)
        marker = {
            "year": year, "chunk": c, "rows": [c * S, c * S + len(cids)], "n": len(cids),
            "first_window_id": cids[0], "last_window_id": cids[-1],
            "input": str(src), "input_sha256": input_sha, "ids_sha256": _ids_hash(cids),
            "npy_sha256": manifest.sha256(cp["npy"]), "ids_file_sha256": manifest.sha256(cp["ids"]),
            "dtype": str(vec.dtype), "shape": list(vec.shape), "max_stored_norm_dev": stored_norm_dev(vec),
            "truncated": truncated, "stats": stats, "encoder": encoder.info(),
            "weights_verified": getattr(encoder, "weights", None),
            "peak_gpu_memory_gb": round(encoder.peak_memory_gb(), 2) if hasattr(encoder, "peak_memory_gb") else None,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "finished": dt.datetime.now().isoformat(timespec="seconds"),
        }
        _json(cp["marker"], marker)            # written last: its presence means the chunk is complete
        done_now += 1
        log.info("year %d chunk %d/%d: %d windows, %.1f windows/s, %d truncated",
                 year, c + 1, n_chunks, len(cids), stats["windows_per_s"] or 0, len(truncated))
        _register(cp["npy"], f"embeddings {year} chunk {c}: {len(cids)} windows", sample)

    return finalise_year(params, paths, year, input_sha=input_sha, n_windows=len(ids), n_chunks=n_chunks,
                         sample=sample)


def finalise_year(params: dict, paths: dict, year: int, *, input_sha: str, n_windows: int, n_chunks: int,
                  sample: bool) -> Path:
    ydir = _dirs(paths)["out"] / str(year)
    markers = [json.loads(chunk_paths(ydir, c)["marker"].read_text()) for c in range(n_chunks)]
    secs = sum(m["stats"]["seconds"] for m in markers)
    enc = {json.dumps(m["encoder"], sort_keys=True) for m in markers}
    e = params["embedding"]
    rec = {
        "year": year, "n_windows": n_windows, "n_chunks": n_chunks, "input_sha256": input_sha,
        "model": e["model"], "hf_repo": e.get("hf_repo"), "model_revision": e["model_revision"],
        "embedding_params": {k: v for k, v in e.items() if k != "weights_sha256"},
        "weights_verified": [json.loads(x) for x in sorted({json.dumps(m.get("weights_verified"), sort_keys=True)
                                                            for m in markers})],
        "encoders": [json.loads(x) for x in sorted(enc)],   # >1 entry if chunks ran on different GPUs/libraries
        "seconds_embedding": round(secs, 1), "windows_per_s": round(n_windows / secs, 2) if secs else None,
        "tokens": sum(m["stats"]["tokens"] for m in markers),
        "padded_tokens": sum(m["stats"]["padded_tokens"] for m in markers),
        "peak_gpu_memory_gb": max((m["peak_gpu_memory_gb"] or 0) for m in markers),
        "truncated": [t for m in markers for t in m["truncated"]],
        "max_stored_norm_dev": max(m["max_stored_norm_dev"] for m in markers),
        "chunks": [{k: m[k] for k in ("chunk", "n", "npy_sha256", "ids_file_sha256", "ids_sha256", "slurm_job")}
                   for m in markers],
    }
    if len(rec["encoders"]) > 1:
        log.warning("year %d: chunks were embedded with %d different encoder set-ups", year, len(rec["encoders"]))
    out = ydir / f"embed_{year}.json"
    _json(out, rec)
    log.info("year %d complete: %d windows in %d chunks, %d truncated", year, n_windows, n_chunks,
             len(rec["truncated"]))
    _register(out, f"embedding record {year}: {n_windows} windows, {n_chunks} chunks", sample)
    return out


# --- Sizing test (not part of the outputs) ---------------------------------------------------

def run_test(params: dict, paths: dict, k: int, encoder, *, n_windows: int,
             configs: list[tuple[int, int]]) -> Path:
    """Embed an evenly spaced sample of one year's windows under several (batch_size, max_batch_tokens)
    settings; record speed and memory, and how far vectors move between settings. Also token-count the
    whole year (truncations, total tokens). Written under embeddings/_test/, never registered."""
    e = params["embedding"]
    year = shard_year(params, k)
    _, _ids, texts = read_windows(params, paths, year)
    t0 = time.perf_counter()
    all_len = encoder.token_lengths(texts)
    tok_secs = time.perf_counter() - t0
    step = max(1, len(texts) // n_windows)
    pick = list(range(0, len(texts), step))[:n_windows]
    sample = [texts[i] for i in pick]
    runs, ref = [], None
    for bs, mbt in configs:
        if hasattr(encoder, "torch"):
            encoder.torch.cuda.reset_peak_memory_stats()
        try:
            u, _, stats = embed_texts(encoder, sample, e, batch_size=bs, max_batch_tokens=mbt)
        except Exception as exc:  # noqa: BLE001  (e.g. CUDA out of memory: record it and try the next setting)
            runs.append({"batch_size": bs, "max_batch_tokens": mbt, "error": repr(exc)[:300]})
            if hasattr(encoder, "torch"):
                encoder.torch.cuda.empty_cache()
            continue
        if ref is None:
            ref = u
        runs.append({"batch_size": bs, "max_batch_tokens": mbt, **stats,
                     "peak_gpu_memory_gb": round(encoder.peak_memory_gb(), 2) if hasattr(encoder, "peak_memory_gb") else None,
                     "min_cosine_vs_first": float((u * ref).sum(1).min()),
                     "max_abs_diff_vs_first": float(np.abs(u - ref).max())})
    a = np.array(all_len)
    rec = {"year": year, "n_windows_year": len(texts), "n_sample": len(sample), "encoder": encoder.info(),
           "tokenize_seconds_year": round(tok_secs, 1),
           "tokens_year": {"total": int(a.sum()), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
                           "p99": float(np.percentile(a, 99)), "max": int(a.max()),
                           "over_max_length": int((a > int(e["max_length"])).sum())},
           "runs": runs, "slurm_job": os.environ.get("SLURM_JOB_ID")}
    out = _dirs(paths)["out"] / "_test" / f"test_{year}_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    _json(out, rec)
    return out


# --- Phrases ---------------------------------------------------------------------------------

def phrase_rows(params: dict, phrases: dict) -> list[dict]:
    """Rows to embed: retrieval phrases get the query instruction; axis anchors are plain documents."""
    e = params["embedding"]
    if phrases.get("status") != "final":
        raise ValueError("config/phrases.yaml has status != final; settle the lists (decision log) first")
    topics, axes = params["corpus"]["topics"], params["axes"]["axes"]
    if sorted(phrases["retrieval"]) != sorted(topics) or sorted(phrases["axes"]) != sorted(axes):
        raise ValueError("phrases.yaml topics/axes do not match corpus.topics / axes.axes in params.yaml")
    rows = []
    for topic in topics:
        lst = phrases["retrieval"][topic]
        if not lst:
            raise ValueError(f"no retrieval phrases for {topic}")
        for i, t in enumerate(lst):
            rows.append({"kind": "retrieval", "group": topic, "pole": None, "idx": i, "text": t,
                         "input_text": e["instruction_template"].format(task=e["retrieval_task"], text=t)})
    for axis in axes:
        for pole in ("pos", "neg"):
            lst = phrases["axes"][axis][pole]
            if not lst:
                raise ValueError(f"no anchors for {axis} {pole}")
            for i, t in enumerate(lst):
                rows.append({"kind": "axis", "group": axis, "pole": pole, "idx": i, "text": t, "input_text": t})
    return rows


def embed_phrases(params: dict, paths: dict, encoder, *, phrases_file: Path = PHRASES_FILE,
                  sample: bool = False) -> Path:
    phrases = yaml.safe_load(phrases_file.read_text())
    rows = phrase_rows(params, phrases)
    e = params["embedding"]
    u, lengths, stats = embed_texts(encoder, [r["input_text"] for r in rows], e)
    if max(lengths) > int(e["max_length"]):
        raise ValueError("a phrase is longer than embedding.max_length")
    out_dir = _dirs(paths)["out"] / "phrases"
    table = pa.table({
        **{c: [r[c] for r in rows] for c in ("kind", "group", "pole", "idx", "text", "input_text")},
        "vector": pa.array(list(u), pa.list_(pa.float32(), u.shape[1])),
    })
    buf = io.BytesIO()
    pq.write_table(table, buf)
    out = out_dir / "phrases.parquet"
    atomic_write_bytes(out, buf.getvalue())
    _json(out_dir / "phrases.json", {
        "phrases_file": str(phrases_file), "phrases_sha256": manifest.sha256(phrases_file),
        "n": len(rows), "model_revision": e["model_revision"],
        "embedding_params": {k: v for k, v in e.items() if k != "weights_sha256"},
        "weights_verified": getattr(encoder, "weights", None), "encoder": encoder.info(), "stats": stats,
        "parquet_sha256": manifest.sha256(out),
    })
    _register(out, f"phrase vectors: {len(rows)} (phrases.yaml {manifest.sha256(phrases_file)[:12]})", sample)
    _register(out_dir / "phrases.json", "phrase embedding record", sample)
    return out


# --- Audit (CPU) -----------------------------------------------------------------------------

def audit(params: dict, paths: dict, *, sample: bool = False, block: int = 50_000) -> Path:
    """Every window_id of every year exactly once, in order, with a stored norm within tolerance."""
    e = params["embedding"]
    tol = float(e["norm_tol_stored"])
    out_dir = _dirs(paths)["out"]
    years, problems, seen, n_total, n_trunc = {}, [], set(), 0, 0
    for k in range(n_shards(params)):
        year = shard_year(params, k)
        src, ids, _ = read_windows(params, paths, year)
        rec_path = out_dir / str(year) / f"embed_{year}.json"
        if not rec_path.exists():
            problems.append(f"{year}: no embed_{year}.json (year not finished)")
            continue
        rec = json.loads(rec_path.read_text())
        if rec["input_sha256"] != manifest.sha256(src):
            problems.append(f"{year}: windows file changed after embedding")
        dims = {enc["dim"] for enc in rec["encoders"]}
        if len(dims) != 1 or any(enc["encoder"] != "fake" and enc["dim"] != int(e["dim"]) for enc in rec["encoders"]):
            problems.append(f"{year}: encoder dimension {sorted(dims)} (embedding.dim {e['dim']})")
        dim = min(dims)
        got: list[str] = []
        max_dev, nonfinite = 0.0, 0
        for c in range(rec["n_chunks"]):
            cp = chunk_paths(out_dir / str(year), c)
            cids = pq.read_table(cp["ids"]).column("window_id").to_pylist()
            v = np.load(cp["npy"], mmap_mode="r")
            if v.shape != (len(cids), dim) or str(v.dtype) != e["storage_dtype"]:
                problems.append(f"{year} chunk {c}: shape {v.shape} dtype {v.dtype}")
            for a in range(0, len(v), block):
                x = np.asarray(v[a:a + block], dtype=np.float32)
                nonfinite += int((~np.isfinite(x)).any(axis=1).sum())
                if len(x):
                    max_dev = max(max_dev, float(np.abs(np.linalg.norm(x, axis=1) - 1).max()))
            got.extend(cids)
        if got != ids:
            problems.append(f"{year}: chunk window_ids differ from windows_{year}.parquet "
                            f"({len(got)} vs {len(ids)})")
        dup = seen.intersection(got)
        if dup:
            problems.append(f"{year}: {len(dup)} window_ids also appear in an earlier year")
        seen.update(got)
        if max_dev > tol or nonfinite:
            problems.append(f"{year}: max |norm - 1| {max_dev:.2e}, non-finite rows {nonfinite}")
        n_total += len(got)
        n_trunc += len(rec["truncated"])
        years[str(year)] = {"n_windows": len(got), "n_chunks": rec["n_chunks"], "max_norm_dev": max_dev,
                            "truncated": len(rec["truncated"]), "windows_per_s": rec["windows_per_s"]}
    res = {"ok": not problems, "problems": problems, "n_windows": n_total, "n_truncated": n_trunc,
           "norm_tol_stored": tol, "years": years}
    out = out_dir / "embed_audit.json"
    _json(out, res)
    log.info("audit: %d windows, %d truncated, %d problems", n_total, n_trunc, len(problems))
    _register(out, f"embedding audit: {n_total} windows, ok={not problems}", sample)
    return out
