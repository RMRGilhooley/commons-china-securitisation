"""Stage: windows (sentence segmentation and 3-sentence sliding windows, weighted 1/K).

See pipeline.py for inputs and outputs and sentences.py for the segmentation rules.
"""
from .pipeline import SCHEMA, run_shard, summary, window_records, windows_for
from .sentences import SentenceSplitter

__all__ = ["SCHEMA", "SentenceSplitter", "run_shard", "summary", "window_records", "windows_for"]
