"""Stage 10_ingest. Thin entry point; logic lives in hansard_sec.ingest.

    python 05_SRC/scripts/10_ingest.py --step prepare            # once: snapshot source indexes
    python 05_SRC/scripts/10_ingest.py --step shard --shard 3    # one year (SLURM_ARRAY_TASK_ID)
    python 05_SRC/scripts/10_ingest.py --step all --sample       # local smoke test on the sample slice
"""
import argparse
import logging

from hansard_sec.config import load_params, load_paths
from hansard_sec.ingest import n_shards, prepare, run_shard


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["prepare", "shard", "all"], default="shard")
    ap.add_argument("--shard", type=int, default=None, help="shard index, e.g. SLURM_ARRAY_TASK_ID")
    ap.add_argument("--sample", action="store_true", help="run on the small local slice")
    ap.add_argument("--force", action="store_true", help="redo outputs that already exist")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    params, paths = load_params(), load_paths()

    if args.sample and paths["profile"] != "local":
        raise SystemExit("--sample is for DISS_PROFILE=local only")
    if not args.sample and paths["profile"] == "local":
        raise SystemExit("Full ingest must not run on the Mac (CLAUDE.md). Use --sample, or run on SCRTP.")

    if args.step in ("prepare", "all"):
        prepare(params, paths, sample=args.sample, force=args.force)
    if args.step == "shard":
        if args.shard is None:
            raise SystemExit(f"--step shard needs --shard K (0..{n_shards(params) - 1})")
        run_shard(params, paths, args.shard, sample=args.sample, force=args.force)
    if args.step == "all":
        shards = [args.shard] if args.shard is not None else range(n_shards(params))
        for k in shards:
            run_shard(params, paths, k, sample=args.sample, force=args.force)


if __name__ == "__main__":
    main()
