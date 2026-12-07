#!/bin/bash
# Stage 20_clean on SCRTP. CPU-only, no network, ~1-3 min per year expected.
#
# Run from the repo root on SCRTP, after stage 10_ingest has finished:
#   1) shards 0-15 (= years 2010-2025)
#        jid=$(sbatch --parsable --array=0-15 05_SRC/hpc/slurm/clean.sbatch)
#   2) corpus flow table (all years), once the shards succeed
#        sbatch --dependency=afterok:$jid --export=ALL,STEP=summary 05_SRC/hpc/slurm/clean.sbatch
#
# Resumable: finished shards (entries_<year>.parquet) are skipped.
# Redo every shard after a rule change:
#   sbatch --export=ALL,FORCE=1 --array=0-15 05_SRC/hpc/slurm/clean.sbatch
#
#SBATCH --job-name=diss-clean
#SBATCH --output=05_SRC/hpc/logs/%x-%A_%a.out
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G                   # one year of records (~100k, text twice) plus people.json
#SBATCH --partition=compute

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p 05_SRC/hpc/logs
export DISS_PROFILE=scrtp
module load PyTorch/2.0-Miniconda3-4.12.0-Python-3.11.3
source "$HOME/venvs/hansard-sec/bin/activate"

STEP="${STEP:-shard}"
echo "commit: $(git rev-parse --short HEAD)  stage: 20_clean  step: ${STEP}  job: ${SLURM_JOB_ID}  task: ${SLURM_ARRAY_TASK_ID:-none}"

if [[ "$STEP" == "summary" ]]; then
    python 05_SRC/scripts/20_clean.py --step summary
else
    if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        echo "shard step must be submitted as an array (--array=0-15)" >&2
        exit 2
    fi
    python 05_SRC/scripts/20_clean.py --step shard --shard "${SLURM_ARRAY_TASK_ID}" ${FORCE:+--force}
fi
