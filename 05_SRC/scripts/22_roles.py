"""Stage 22_roles. Thin entry point; logic lives in hansard_sec.roles.

    python 05_SRC/scripts/22_roles.py --step fetch          # Members API biographies (network; SCRTP)
    python 05_SRC/scripts/22_roles.py --step spells         # dated spells from the biographies
    python 05_SRC/scripts/22_roles.py --step shard --shard 3  # roles for one year's entries
    python 05_SRC/scripts/22_roles.py --step summary        # tables in 06_Outputs/Tables
    python 05_SRC/scripts/22_roles.py --step all --sample --limit 25   # local smoke test
"""
import argparse
import logging

from hansard_sec.config import load_params, load_paths
from hansard_sec.ingest.pipeline import n_shards
from hansard_sec.roles import pipeline as rp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["fetch", "spells", "shard", "summary", "all"], default="shard")
    ap.add_argument("--shard", type=int, default=None, help="shard index, e.g. SLURM_ARRAY_TASK_ID")
    ap.add_argument("--sample", action="store_true", help="run on the small local slice")
    ap.add_argument("--limit", type=int, default=None, help="fetch at most this many biographies (smoke test)")
    ap.add_argument("--force", action="store_true", help="redo outputs that already exist")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    params, paths = load_params(), load_paths()
    if args.sample and paths["profile"] != "local":
        raise SystemExit("--sample is for DISS_PROFILE=local only")
    if not args.sample and paths["profile"] == "local":
        raise SystemExit("Full runs must not run on the Mac (CLAUDE.md). Use --sample, or run on SCRTP.")

    if args.step in ("fetch", "all"):
        rp.run_fetch(params, paths, sample=args.sample, limit=args.limit, force=args.force)
    if args.step in ("spells", "all"):
        rp.run_spells(params, paths, sample=args.sample)
    if args.step == "shard":
        if args.shard is None:
            raise SystemExit(f"--step shard needs --shard K (0..{n_shards(params) - 1})")
        rp.run_shard(params, paths, args.shard, sample=args.sample, force=args.force)
    if args.step == "all":
        for k in range(n_shards(params)):
            rp.run_shard(params, paths, k, sample=args.sample, force=args.force)
    if args.step in ("summary", "all"):
        rp.summary(params, paths, sample=args.sample)


if __name__ == "__main__":
    main()
