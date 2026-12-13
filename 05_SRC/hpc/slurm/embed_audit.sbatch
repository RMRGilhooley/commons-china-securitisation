#!/bin/bash
# Stage 30_embed audit on Blythe (CPU, no network): every window_id of every year exactly once and in
# order, stored norms within embedding.norm_tol_stored, truncations counted. Reads all ~54 GB of vectors.
#
# Run from the repo root on Blythe, after every embedding task has finished:
#   sbatch 05_SRC/hpc/slurm/embed_audit.sbatch
#
#SBATCH --job-name=diss-embed-audit
#SBATCH --output=05_SRC/hpc/logs/%x-%j.out
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G                  # one year's window_ids plus a 50k-row block of vectors at a time
#SBATCH --partition=compute

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p 05_SRC/hpc/logs
export DISS_PROFILE=blythe
module load Python/3.11.3-GCCcore-12.3.0
source /springbrook/share/soc/poukfr/venvs/hansard-sec/bin/activate

echo "commit: $(git rev-parse --short HEAD)  stage: 30_embed  step: audit  job: ${SLURM_JOB_ID}"
python 05_SRC/scripts/30_embed.py --step audit
