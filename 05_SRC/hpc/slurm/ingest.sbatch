#!/bin/bash
# Stage 10_ingest (Hansard scraper) on SCRTP. Network-bound, CPU-light, no GPU.
#
# Two submissions, run from the repo root on SCRTP:
#   1) prepare (once): snapshots people.json, the ParlParse listings, the Committees API index and
#      the Internet Archive inventory of pre-2013 evidence (~500 requests to web.archive.org at
#      1.5 s; the CDX index can be slow, hence the longer time limit)
#        jid=$(sbatch --parsable --time=02:00:00 --export=ALL,STEP=prepare 05_SRC/hpc/slurm/ingest.sbatch)
#   2) shards 0-15 (= years 2010-2025), at most 2 at a time to stay polite to the sources
#        sbatch --dependency=afterok:$jid --array=0-15%2 05_SRC/hpc/slurm/ingest.sbatch
#
# Resumable: finished shards (speeches_<year>.parquet) are skipped; raw files are never re-downloaded.
# Re-run a failed shard with:  sbatch --array=<k> 05_SRC/hpc/slurm/ingest.sbatch
# Re-parse every shard after a parser fix (no network needed):
#   sbatch --export=ALL,FORCE=1 --array=0-15%4 05_SRC/hpc/slurm/ingest.sbatch
#
# INTERNET ACCESS: steps check that they can reach theyworkforyou.com, committees-api.parliament.uk
# and web.archive.org (only when they still need to download something) and stop with a clear error
# if not. If SCRTP compute nodes have no outbound access, this stage cannot run as a batch job; ask
# SCRTP support where network-bound jobs should run. (A --force re-parse of already-downloaded
# files needs no network.)
#
#SBATCH --job-name=diss-ingest
#SBATCH --output=05_SRC/hpc/logs/%x-%A_%a.out
#SBATCH --time=01:00:00            # per shard: ~250-300 Parliament requests at >=1 s; 2010-13 shards
                                   # add ~100 archive pages at 1.5 s. TODO confirm after first run
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G                   # people.json (28 MB) is held in memory; ample headroom
#SBATCH --partition=compute

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p 05_SRC/hpc/logs
export DISS_PROFILE=scrtp
module load PyTorch/2.0-Miniconda3-4.12.0-Python-3.11.3
source "$HOME/venvs/hansard-sec/bin/activate"

STEP="${STEP:-shard}"
echo "commit: $(git rev-parse --short HEAD)  stage: 10_ingest  step: ${STEP}  job: ${SLURM_JOB_ID}  task: ${SLURM_ARRAY_TASK_ID:-none}"

if [[ "$STEP" == "prepare" ]]; then
    python 05_SRC/scripts/10_ingest.py --step prepare
else
    if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        echo "shard step must be submitted as an array (--array=0-15%2)" >&2
        exit 2
    fi
    # FORCE=1 re-parses shards that already exist (raw files are reused; no downloads needed).
    python 05_SRC/scripts/10_ingest.py --step shard --shard "${SLURM_ARRAY_TASK_ID}" ${FORCE:+--force}
fi
