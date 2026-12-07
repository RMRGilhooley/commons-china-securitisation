#!/bin/bash
# Stage 27_feasibility on SCRTP: China keyword counts per MP and sitting month. CPU-only, no network.
# Reads interim/clean/entries_<year>.parquet (stage 20_clean); expected run time ~10-20 min.
#
# Run from the repo root on SCRTP:
#   sbatch 05_SRC/hpc/slurm/feasibility.sbatch
#
#SBATCH --job-name=diss-feasibility
#SBATCH --output=05_SRC/hpc/logs/%x-%j.out
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G                  # one year of entry text at a time, plus the count tables
#SBATCH --partition=compute

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p 05_SRC/hpc/logs
export DISS_PROFILE=scrtp
module load PyTorch/2.0-Miniconda3-4.12.0-Python-3.11.3
source "$HOME/venvs/hansard-sec/bin/activate"

echo "commit: $(git rev-parse --short HEAD)  stage: 27_feasibility  job: ${SLURM_JOB_ID}"
python 05_SRC/scripts/27_feasibility.py
