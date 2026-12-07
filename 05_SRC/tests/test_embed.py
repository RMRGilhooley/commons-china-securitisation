"""Stage 30_embed with the fake encoder: chunking, resume, ordering, normalisation, records, phrases.
The 8B model is never loaded here."""
import copy
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from hansard_sec.config import load_params
from hansard_sec.embed import (
    FakeEncoder,
    audit,
    chunk_paths,
    embed_phrases,
    embed_texts,
    make_batches,
    normalise,
    phrase_rows,
    run_shard,
    to_storage,
)

YEAR = 2010   # shard 0


def _params(chunk_size=7, batch_size=4, max_batch_tokens=40, max_length=8192):
    p = copy.deepcopy(load_params())
    p["embedding"].update(chunk_size=chunk_size, batch_size=batch_size, max_batch_tokens=max_batch_tokens,
                          max_length=max_length)
    p["corpus"]["start"], p["corpus"]["end"] = "2010-05-18", "2010-12-31"   # one shard only
    return p


def _texts(n):
    # Varied lengths so that sorting by length really reorders the windows.
    return [" ".join(f"w{i}_{j}" for j in range(1 + (i * 7) % 13)) for i in range(n)]


def _paths(tmp_path, n=23, texts=None):
    win = tmp_path / "interim" / "windows"
    win.mkdir(parents=True)
    texts = texts or _texts(n)
    ids = [f"rec{i // 3}#{i % 3}" for i in range(len(texts))]
    pq.write_table(pa.table({"window_id": ids, "text": texts}), win / f"windows_{YEAR}.parquet")
    return {"profile": "local", "interim": tmp_path / "interim", "embeddings": tmp_path / "emb"}, ids, texts


class CountingFactory:
    def __init__(self, **kw):
        self.calls, self.kw = 0, kw

    def __call__(self):
        self.calls += 1
        self.enc = FakeEncoder(**self.kw)
        return self.enc


def _load_year(paths, n_chunks):
    vecs, ids = [], []
    for c in range(n_chunks):
        cp = chunk_paths(paths["embeddings"] / str(YEAR), c)
        vecs.append(np.load(cp["npy"]))
        ids += pq.read_table(cp["ids"]).column("window_id").to_pylist()
    return np.concatenate(vecs), ids


# --- core ------------------------------------------------------------------------------------

def test_make_batches_respects_both_caps_and_covers_everything():
    lengths = [50, 30, 12, 10, 10, 9, 5, 5, 5, 5, 5, 1]
    b = make_batches(lengths, batch_size=4, max_batch_tokens=40)
    assert b[0] == (0, 1)                                   # 50 > budget: alone
    assert [x for a, z in b for x in range(a, z)] == list(range(len(lengths)))
    for a, z in b:
        assert z - a <= 4
        assert z - a == 1 or (z - a) * lengths[a] <= 40


def test_vectors_do_not_depend_on_batching_and_are_unit_length():
    p = _params()["embedding"]
    texts = _texts(30)
    ref = normalise(FakeEncoder().embed_batch(texts), 1e-5)            # one batch, input order
    for bs, mbt in [(1, 10_000), (4, 40), (64, 10_000)]:
        u, lengths, _ = embed_texts(FakeEncoder(), texts, p, batch_size=bs, max_batch_tokens=mbt)
        np.testing.assert_allclose(u, ref, rtol=0, atol=1e-6)
        assert lengths == [len(t.split()) + 1 for t in texts]
    assert np.abs(np.linalg.norm(u, axis=1) - 1).max() < 1e-6


def test_normalise_rejects_zero_and_nonfinite_rows():
    with pytest.raises(FloatingPointError):
        normalise(np.array([[1.0, 0.0], [0.0, 0.0]]), 1e-5)
    with pytest.raises(FloatingPointError):
        normalise(np.array([[np.nan, 1.0]]), 1e-5)


def test_float16_storage_keeps_unit_norm_within_tolerance():
    e = _params()["embedding"]
    u = normalise(np.random.default_rng(0).standard_normal((200, 4096)), 1e-5)
    s = to_storage(u, e)
    assert s.dtype == np.float16
    assert np.abs(np.linalg.norm(s.astype(np.float32), axis=1) - 1).max() < float(e["norm_tol_stored"])
    assert float((s.astype(np.float32) * u).sum(1).min()) > 0.9999


# --- shard: chunks, order, resume -------------------------------------------------------------

def test_shard_writes_chunks_in_window_order(tmp_path):
    paths, ids, texts = _paths(tmp_path, n=23)
    f = CountingFactory()
    rec_path = run_shard(_params(chunk_size=7), paths, 0, f, sample=True)
    rec = json.loads(rec_path.read_text())
    assert rec["n_chunks"] == 4 and rec["n_windows"] == 23 and rec["truncated"] == []
    vecs, got = _load_year(paths, 4)
    assert got == ids                                              # exactly once, in file order
    ref = normalise(FakeEncoder().embed_batch(texts), 1e-5).astype(np.float16)
    np.testing.assert_array_equal(vecs, ref)                      # row i is window i
    assert max(f.enc.batches) <= 4


def test_resume_skips_finished_chunks_and_matches_a_single_run(tmp_path):
    p = _params(chunk_size=5)
    paths, _, _ = _paths(tmp_path / "a", n=23)
    f = CountingFactory()
    assert run_shard(p, paths, 0, f, sample=True, max_chunks=2) is None      # stopped early
    done = {c: chunk_paths(paths["embeddings"] / str(YEAR), c)["marker"].exists() for c in range(5)}
    assert done == {0: True, 1: True, 2: False, 3: False, 4: False}
    m0 = chunk_paths(paths["embeddings"] / str(YEAR), 0)["npy"].stat().st_mtime_ns
    run_shard(p, paths, 0, f, sample=True)                                    # resume
    assert chunk_paths(paths["embeddings"] / str(YEAR), 0)["npy"].stat().st_mtime_ns == m0
    assert sum(f.enc.batches) == 23 - 10                                      # only chunks 2-4 embedded
    run_shard(p, paths, 0, f, sample=True)                                    # all done: no model at all
    assert f.calls == 2
    paths_b, _, _ = _paths(tmp_path / "b", n=23)
    run_shard(p, paths_b, 0, CountingFactory(), sample=True)
    np.testing.assert_array_equal(_load_year(paths, 5)[0], _load_year(paths_b, 5)[0])


def test_changed_windows_file_stops_the_run_unless_forced(tmp_path):
    p = _params(chunk_size=5)
    paths, _, texts = _paths(tmp_path, n=12)
    run_shard(p, paths, 0, CountingFactory(), sample=True, max_chunks=1)
    src = paths["interim"] / "windows" / f"windows_{YEAR}.parquet"
    texts[0] = "changed text"
    pq.write_table(pa.table({"window_id": [f"x#{i}" for i in range(12)], "text": texts}), src)
    with pytest.raises(RuntimeError, match="different"):
        run_shard(p, paths, 0, CountingFactory(), sample=True)
    run_shard(p, paths, 0, CountingFactory(), sample=True, force=True)
    assert _load_year(paths, 3)[1] == [f"x#{i}" for i in range(12)]


def test_truncated_windows_are_listed(tmp_path):
    texts = ["short one", " ".join(["long"] * 30), "also short"]
    paths, ids, _ = _paths(tmp_path, texts=texts)
    rec = json.loads(run_shard(_params(max_length=10), paths, 0, CountingFactory(max_length=10),
                               sample=True).read_text())
    assert rec["truncated"] == [{"window_id": ids[1], "tokens": 31}]


# --- audit ------------------------------------------------------------------------------------

def test_audit_passes_then_catches_a_bad_vector(tmp_path):
    p = _params(chunk_size=5)
    paths, _, _ = _paths(tmp_path, n=12)
    run_shard(p, paths, 0, CountingFactory(), sample=True)
    res = json.loads(audit(p, paths, sample=True).read_text())
    assert res["ok"] and res["n_windows"] == 12
    npy = chunk_paths(paths["embeddings"] / str(YEAR), 1)["npy"]
    v = np.load(npy)
    v[0] *= 2
    np.save(npy, v)
    res = json.loads(audit(p, paths, sample=True).read_text())
    assert not res["ok"] and "norm" in res["problems"][0]


# --- phrases ----------------------------------------------------------------------------------

def _phrases(status="final"):
    return {"status": status,
            "retrieval": {t: [f"{t} phrase a", f"{t} phrase b"] for t in ["china", "russia", "germany", "net_zero"]},
            "axes": {a: {"pos": ["p one", "p two"], "neg": ["n one", "n two"]}
                     for a in ["A_favourability", "B_securitisation"]}}


def test_draft_phrases_are_refused():
    with pytest.raises(ValueError, match="final"):
        phrase_rows(_params(), _phrases("draft"))
    bad = _phrases()
    bad["retrieval"]["china"] = []
    with pytest.raises(ValueError, match="china"):
        phrase_rows(_params(), bad)


def test_instruction_only_on_retrieval_phrases(tmp_path):
    p = _params()
    rows = phrase_rows(p, _phrases())
    task = p["embedding"]["retrieval_task"]
    ret = [r for r in rows if r["kind"] == "retrieval"]
    ax = [r for r in rows if r["kind"] == "axis"]
    assert len(ret) == 8 and len(ax) == 8
    assert all(r["input_text"] == f"Instruct: {task}\nQuery:{r['text']}" for r in ret)
    assert all(r["input_text"] == r["text"] for r in ax)
    f = tmp_path / "phrases.yaml"
    f.write_text(yaml.safe_dump(_phrases()))
    out = embed_phrases(p, {"embeddings": tmp_path / "emb", "interim": tmp_path}, FakeEncoder(),
                        phrases_file=f, sample=True)
    t = pq.read_table(out)
    v = np.array(t.column("vector").to_pylist(), dtype=np.float32)
    assert t.num_rows == 16 and np.abs(np.linalg.norm(v, axis=1) - 1).max() < 1e-5


def test_repo_phrases_file_matches_params():
    from hansard_sec.embed.pipeline import PHRASES_FILE
    ph, p = yaml.safe_load(PHRASES_FILE.read_text()), load_params()
    assert ph["status"] in ("draft", "final")
    assert sorted(ph["retrieval"]) == sorted(p["corpus"]["topics"])
    assert sorted(ph["axes"]) == sorted(p["axes"]["axes"])
