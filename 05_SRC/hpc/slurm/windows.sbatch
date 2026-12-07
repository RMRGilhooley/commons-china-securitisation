#!/bin/bash
# Stage 25_window on SCRTP. CPU-only, no network; ~4-6 min per year expected (pysbd ~2,500 sentences/s).
#
# Run from the repo root on SCRTP, after stage 20_clean has finished:
#   1) shards 0-15 (= years 2010-2025)
#        jid=$(sbatch --parsable --array=0-15 05_SRC/hpc/slurm/windows.sbatch)
#   2) windows summary table (all years), once the shards succeed
#        sbatch --dependency=afterok:$jid --export=ALL,STEP=summary 05_SRC/hpc/slurm/windows.sbatch
#
# Resumable: finished shards (windows_<year>.parquet) are skipped.
# Redo every shard after a rule change:
#   sbatch --export=ALL,FORCE=1 --array=0-15 05_SRC/hpc/slurm/windows.sbatch
#
#SBATCH --job-name=diss-window
#SBATCH --output=05_SRC/hpc/logs/%x-%A_%a.out
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G                   # one year of entries plus its windows (~3x the text)
#SBATCH --partition=compute

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p 05_SRC/hpc/logs
export DISS_PROFILE=scrtp
module load PyTorch/2.0-Miniconda3-4.12.0-Python-3.11.3
source "$HOME/venvs/hansard-sec/bin/activate"

STEP="${STEP:-shard}"
echo "commit: $(git rev-parse --short HEAD)  stage: 25_window  step: ${STEP}  job: ${SLURM_JOB_ID}  task: ${SLURM_ARRAY_TASK_ID:-none}"

if [[ "$STEP" == "summary" ]]; then
    python 05_SRC/scripts/25_window.py --step summary
else
    if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        echo "shard step must be submitted as an array (--array=0-15)" >&2
        exit 2
    fi
    python 05_SRC/scripts/25_window.py --step shard --shard "${SLURM_ARRAY_TASK_ID}" ${FORCE:+--force}
fi
