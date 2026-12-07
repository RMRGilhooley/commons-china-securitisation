#!/bin/bash
# Stage 22_roles on SCRTP. Run from the repo root, after stage 20_clean:
#   1) fetch Members API biographies (network; ~1,500 requests at >= 1 s, resumable)
#        jid1=$(sbatch --parsable --time=01:00:00 --export=ALL,STEP=fetch 05_SRC/hpc/slurm/roles.sbatch)
#   2) dated spells (no network)
#        jid2=$(sbatch --parsable --dependency=afterok:$jid1 --export=ALL,STEP=spells 05_SRC/hpc/slurm/roles.sbatch)
#   3) roles for every entry, one job per year
#        jid3=$(sbatch --parsable --dependency=afterok:$jid2 --array=0-15 05_SRC/hpc/slurm/roles.sbatch)
#   4) summary tables, once the shards succeed
#        sbatch --dependency=afterok:$jid3 --export=ALL,STEP=summary 05_SRC/hpc/slurm/roles.sbatch
#
# Resumable: downloaded biographies and finished shards are skipped. Redo the shards with FORCE=1.
#
#SBATCH --job-name=diss-roles
#SBATCH --output=05_SRC/hpc/logs/%x-%A_%a.out
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --partition=compute

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p 05_SRC/hpc/logs
export DISS_PROFILE=scrtp
module load PyTorch/2.0-Miniconda3-4.12.0-Python-3.11.3
source "$HOME/venvs/hansard-sec/bin/activate"

STEP="${STEP:-shard}"
echo "commit: $(git rev-parse --short HEAD)  stage: 22_roles  step: ${STEP}  job: ${SLURM_JOB_ID}  task: ${SLURM_ARRAY_TASK_ID:-none}"

if [[ "$STEP" == "shard" ]]; then
    if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        echo "shard step must be submitted as an array (--array=0-15)" >&2
        exit 2
    fi
    python 05_SRC/scripts/22_roles.py --step shard --shard "${SLURM_ARRAY_TASK_ID}" ${FORCE:+--force}
else
    python 05_SRC/scripts/22_roles.py --step "$STEP" ${FORCE:+--force}
fi
