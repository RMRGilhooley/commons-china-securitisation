"""Encoders for stage 30_embed.

An encoder exposes two calls, used by the pipeline:
    token_lengths(texts) -> list[int]          tokens per text INCLUDING the appended EOS, untruncated
    embed_batch(texts)   -> np.ndarray float32 pooled (not yet normalised) vectors, shape (n, dim)
plus .dim and .info() (library versions, device) for the per-year records.

QwenEncoder follows the model card of Qwen/Qwen3-Embedding-8B at the pinned revision: left padding,
the tokenizer appends <|endoftext|>, last-token pooling. Normalisation is done by the pipeline.
FakeEncoder is a small deterministic stand-in for local tests; the 8B model never runs on the Mac.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from .. import manifest

EOS_TOKEN = "<|endoftext|>"
WEIGHT_GLOB = "model-*.safetensors"


# --- Weights --------------------------------------------------------------------------------

def model_dir(params: dict, paths: dict) -> Path:
    e = params["embedding"]
    return Path(paths["models"]) / e["model"] / e["model_revision"]


def download_weights(params: dict, paths: dict) -> Path:
    """Download the pinned revision once (login node; compute jobs run offline)."""
    from huggingface_hub import snapshot_download

    e = params["embedding"]
    if not e.get("model_revision"):
        raise ValueError("embedding.model_revision is not pinned in params.yaml")
    d = model_dir(params, paths)
    snapshot_download(repo_id=e["hf_repo"], revision=e["model_revision"], local_dir=str(d))
    return d


def verify_weights(params: dict, paths: dict) -> dict:
    """SHA-256 of every weight file must equal params.embedding.weights_sha256. Returns a record."""
    d = model_dir(params, paths)
    expected = params["embedding"]["weights_sha256"]
    found = sorted(p.name for p in d.glob(WEIGHT_GLOB))
    if found != sorted(expected):
        raise FileNotFoundError(f"weight files in {d}: {found}; expected {sorted(expected)}")
    rec = {"model_dir": str(d), "files": {}}
    for name in sorted(expected):
        h = manifest.sha256(d / name)
        if h != expected[name]:
            raise ValueError(f"{name}: SHA-256 {h} does not match params.yaml {expected[name]}")
        rec["files"][name] = h
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        rec["files"][name] = manifest.sha256(d / name)
    return rec


# --- Encoders -------------------------------------------------------------------------------

class FakeEncoder:
    """Deterministic: each text maps to a fixed vector (seeded from its SHA-256), scaled by its length
    so that normalisation matters. Token length = words + 1 (the EOS)."""

    def __init__(self, dim: int = 8, max_length: int = 8192):
        self.dim, self.max_length = dim, max_length
        self.batches: list[int] = []          # batch sizes seen, for tests
        self.padded_tokens: list[int] = []

    def token_lengths(self, texts: list[str]) -> list[int]:
        return [len(t.split()) + 1 for t in texts]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        self.batches.append(len(texts))
        self.padded_tokens.append(len(texts) * min(self.max_length, max(self.token_lengths(texts))))
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            seed = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:8], "little")
            out[i] = np.random.default_rng(seed).standard_normal(self.dim) * (1 + len(t) % 7)
        return out

    def info(self) -> dict:
        return {"encoder": "fake", "dim": self.dim}


class QwenEncoder:
    """Qwen3-Embedding on one CUDA GPU, loaded from the local copy of the pinned revision."""

    def __init__(self, params: dict, paths: dict):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("QwenEncoder needs a CUDA GPU (run it on SCRTP, never on the Mac)")
        e = params["embedding"]
        if e["pooling"] != "last_token" or e["padding_side"] != "left":
            raise ValueError("only last-token pooling with left padding is implemented (model card)")
        d = model_dir(params, paths)
        self.torch = torch
        self.max_length = int(e["max_length"])
        self.tok = AutoTokenizer.from_pretrained(d, padding_side="left", local_files_only=True)
        self.eos_id = self.tok.convert_tokens_to_ids(EOS_TOKEN)
        probe = self.tok(["probe"])["input_ids"][0]
        if probe[-1] != self.eos_id:
            raise RuntimeError("tokenizer does not append <|endoftext|>: wrong revision for last-token pooling")
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[e["dtype"]]
        self.model = AutoModel.from_pretrained(
            d, torch_dtype=dtype, attn_implementation=e["attn_implementation"], local_files_only=True,
        ).to("cuda").eval()
        self.dim = int(self.model.config.hidden_size)
        if self.dim != int(e["dim"]):
            raise ValueError(f"model hidden size {self.dim} != embedding.dim {e['dim']}")

    def token_lengths(self, texts: list[str]) -> list[int]:
        return [len(ids) for ids in self.tok(texts, add_special_tokens=True)["input_ids"]]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        b = self.tok(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        # Left padding and an EOS in the last position are what last-token pooling relies on.
        if not bool(b["attention_mask"][:, -1].all()) or not bool((b["input_ids"][:, -1] == self.eos_id).all()):
            raise RuntimeError("last position is not EOS for every row: padding or truncation is wrong")
        b = {k: v.to("cuda") for k, v in b.items()}
        with torch.inference_mode():
            h = self.model(**b, use_cache=False).last_hidden_state[:, -1]
        return h.float().cpu().numpy()

    def peak_memory_gb(self) -> float:
        return self.torch.cuda.max_memory_allocated() / 1e9

    def info(self) -> dict:
        import tokenizers
        import transformers

        t = self.torch
        return {
            "encoder": "qwen", "dim": self.dim, "python": platform.python_version(),
            "torch": t.__version__, "torch_cuda": t.version.cuda, "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__, "numpy": np.__version__,
            "gpu": t.cuda.get_device_name(0), "gpu_count_visible": t.cuda.device_count(),
            "cudnn": t.backends.cudnn.version(), "attn_implementation": self.model.config._attn_implementation,
            "dtype": str(self.model.dtype), "node": platform.node(),
        }


def weights_record_json(rec: dict, params: dict) -> bytes:
    e = params["embedding"]
    return json.dumps({"hf_repo": e["hf_repo"], "revision": e["model_revision"], **rec},
                      indent=1, sort_keys=True).encode("utf-8")
