"""Stage 27_feasibility. Thin entry point; logic lives in hansard_sec.feasibility.

Counts how often MPs speak about China (keyword proxy), to check the design's feasibility before
pre-registration. Reads the cleaned entries; computes no stance scores.

    python 05_SRC/scripts/27_feasibility.py            # full corpus, on SCRTP
    python 05_SRC/scripts/27_feasibility.py --sample   # local smoke test on the sample slice
"""
import argparse
import logging

from hansard_sec.config import load_params, load_paths
from hansard_sec.feasibility import run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="run on the small local slice")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    params, paths = load_params(), load_paths()
    if args.sample and paths["profile"] != "local":
        raise SystemExit("--sample is for DISS_PROFILE=local only")
    if not args.sample and paths["profile"] == "local":
        raise SystemExit("The full count must not run on the Mac (CLAUDE.md). Use --sample, or run on SCRTP.")
    run(params, paths, sample=args.sample)


if __name__ == "__main__":
    main()
