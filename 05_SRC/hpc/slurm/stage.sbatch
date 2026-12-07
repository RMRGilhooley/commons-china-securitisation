#!/bin/bash
# Generic single-job template. Usage: sbatch --export=STAGE=50_axes stage.sbatch
#SBATCH --job-name=diss-stage
#SBATCH --output=05_SRC/hpc/logs/%x-%j.out
#SBATCH --time=02:00:00            # TODO
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8          # TODO
#SBATCH --mem=32G                  # TODO
#SBATCH --partition=compute

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p 05_SRC/hpc/logs
export DISS_PROFILE=scrtp
# TODO: load modules / activate env (see 05_SRC/hpc/env/environment.yml)
module load PyTorch/2.0-Miniconda3-4.12.0-Python-3.11.3
source "$HOME/venvs/hansard-sec/bin/activate"

echo "commit: $(git rev-parse --short HEAD)  stage: ${STAGE}  job: ${SLURM_JOB_ID}"
python 05_SRC/scripts/${STAGE}.py
