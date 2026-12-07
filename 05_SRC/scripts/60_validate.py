"""Stage 60_validate. Thin entry point; logic lives in hansard_sec.validation."""
import argparse

from hansard_sec.config import load_params, load_paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=None, help="shard index, e.g. SLURM_ARRAY_TASK_ID")
    ap.add_argument("--sample", action="store_true", help="run on the small local slice")
    args = ap.parse_args()
    params, paths = load_params(), load_paths()
    raise NotImplementedError("Implement hansard_sec.validation and call it here.")


if __name__ == "__main__":
    main()
