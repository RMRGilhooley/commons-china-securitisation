"""Stage 30_embed. Thin entry point; logic lives in hansard_sec.embed.

On the SCRTP login node (needs internet, no GPU):
    python 05_SRC/scripts/30_embed.py --step download     # pinned revision -> paths["models"], then verify
    python 05_SRC/scripts/30_embed.py --step verify       # SHA-256 of the weights against params.yaml
On a GPU node (05_SRC/hpc/slurm/embed_array.sbatch):
    python 05_SRC/scripts/30_embed.py --step shard --shard 3          # one year, resumes chunk by chunk
    python 05_SRC/scripts/30_embed.py --step test --shard 0 --sweep 16:16384,32:32768,64:65536
    python 05_SRC/scripts/30_embed.py --step phrases                  # config/phrases.yaml (status: final)
On a CPU node:
    python 05_SRC/scripts/30_embed.py --step audit
On the Mac, only with the fake encoder on the sample slice (the 8B model never runs locally):
    DISS_PROFILE=local python 05_SRC/scripts/30_embed.py --step shard --shard 0 --sample
"""
import argparse
import json
import logging

from hansard_sec import manifest
from hansard_sec.config import load_params, load_paths
from hansard_sec.embed import (
    FakeEncoder,
    QwenEncoder,
    audit,
    download_weights,
    embed_phrases,
    model_dir,
    run_shard,
    run_test,
    verify_weights,
)
from hansard_sec.embed.encoder import weights_record_json
from hansard_sec.ingest import n_shards
from hansard_sec.ingest.http import atomic_write_bytes

PRODUCER = "05_SRC/scripts/30_embed.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["download", "verify", "shard", "test", "phrases", "audit"], default="shard")
    ap.add_argument("--shard", type=int, default=None, help="shard index = year - corpus start year")
    ap.add_argument("--sample", action="store_true", help="local slice with the fake encoder (Mac only)")
    ap.add_argument("--force", action="store_true", help="re-embed chunks that already exist")
    ap.add_argument("--max-chunks", type=int, default=None, help="stop after this many new chunks")
    ap.add_argument("--test-windows", type=int, default=4000, help="windows in the sizing sample (--step test)")
    ap.add_argument("--sweep", default="", help="batch_size:max_batch_tokens/... for --step test")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    params, paths = load_params(), load_paths()
    e = params["embedding"]

    local = paths["profile"] == "local"
    if local and not args.sample:
        raise SystemExit("Embedding must not run on the Mac (CLAUDE.md). Use --sample (fake encoder), or SCRTP.")
    if args.sample and not local:
        raise SystemExit("--sample is for DISS_PROFILE=local only")
    if local and args.step in ("download", "verify"):
        raise SystemExit("weights are downloaded and verified on SCRTP only")

    def make_encoder():
        if args.sample:
            return FakeEncoder(dim=8, max_length=int(e["max_length"]))
        rec = verify_weights(params, paths)
        enc = QwenEncoder(params, paths)
        enc.weights = {"revision": e["model_revision"], "sha256_checked": sorted(rec["files"])}
        return enc

    if args.step == "download":
        d = download_weights(params, paths)
        rec = verify_weights(params, paths)
        out = d / "weights_record.json"
        atomic_write_bytes(out, weights_record_json(rec, params))
        for name in sorted(e["weights_sha256"]):
            manifest.register(d / name, PRODUCER, f"{e['hf_repo']} @ {e['model_revision'][:12]}: {name}")
        manifest.register(out, PRODUCER, f"weights record {e['model_revision'][:12]}")
        print(json.dumps(rec, indent=1))
    elif args.step == "verify":
        print(json.dumps(verify_weights(params, paths), indent=1))
        print(f"OK: weights in {model_dir(params, paths)} match params.yaml")
    elif args.step == "shard":
        if args.shard is None:
            raise SystemExit(f"--step shard needs --shard K (0..{n_shards(params) - 1})")
        out = run_shard(params, paths, args.shard, make_encoder, sample=args.sample, force=args.force,
                        max_chunks=args.max_chunks)
        print(f"year record: {out}" if out else "year not finished yet (re-submit to resume)")
    elif args.step == "test":
        if args.shard is None or not args.sweep:
            raise SystemExit("--step test needs --shard K and --sweep bs:tokens,...")
        # "/" or "," between settings ("," cannot be used inside sbatch --export)
        configs = [tuple(int(x) for x in c.split(":")) for c in args.sweep.replace("/", ",").split(",")]
        out = run_test(params, paths, args.shard, make_encoder(), n_windows=args.test_windows, configs=configs)
        print(out.read_text())
    elif args.step == "phrases":
        print(embed_phrases(params, paths, make_encoder(), sample=args.sample))
    elif args.step == "audit":
        out = audit(params, paths, sample=args.sample)
        print(out.read_text())


if __name__ == "__main__":
    main()
