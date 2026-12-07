"""Stage: embed (Qwen3-Embedding-8B vectors of every window, L2-normalised, stored in chunks by year).

See pipeline.py for inputs, outputs and the resume rule, and encoder.py for the model settings.
"""
from .encoder import (
                       FakeEncoder,
                       QwenEncoder,
                       download_weights,
                       model_dir,
                       verify_weights,
)
from .pipeline import (
                       audit,
                       chunk_paths,
                       embed_phrases,
                       embed_texts,
                       make_batches,
                       normalise,
                       phrase_rows,
                       run_shard,
                       run_test,
                       to_storage,
)

__all__ = ["FakeEncoder", "QwenEncoder", "audit", "chunk_paths", "download_weights", "embed_phrases",
           "embed_texts", "make_batches", "model_dir", "normalise", "phrase_rows", "run_shard", "run_test",
           "to_storage", "verify_weights"]
