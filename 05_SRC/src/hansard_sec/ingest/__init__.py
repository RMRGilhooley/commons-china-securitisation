"""Stage: ingest (Hansard scraper).

Sources: ParlParse XML (Commons chamber, Westminster Hall), UK Parliament Committees API
(FAC/Defence oral evidence, from 15 Oct 2013) and ParlParse people.json (ID mapping only).
See pipeline.py for the two steps (prepare, shard) and their outputs.
"""
from .pipeline import SCHEMA, n_shards, prepare, run_shard, shard_year

__all__ = ["SCHEMA", "n_shards", "prepare", "run_shard", "shard_year"]
