#!/bin/bash
# Stage 30_embed on SCRTP GPUs: Qwen3-Embedding-8B on one L40 per task. Runs offline from the weights
# downloaded once on the login node (python 05_SRC/scripts/30_embed.py --step download).
# GPU request and Slurm header follow the SCRTP guidance the author received (partition gpu,
# gres lovelace_l40); keep the number of GPUs in use small.
#
# Run from the repo root on SCRTP:
#   1) sizing test: one task, a 4,000-window sample of 2010 under several batch settings;
#      written to embeddings/_test/ and never registered
#        sbatch --time=01:00:00 --export=ALL,STEP=test,SWEEP=16:16384/32:32768/64:65536 05_SRC/hpc/slurm/embed_array.sbatch
#   2) all years, shards 0-15 (= 2010-2025), at most N GPUs at once (%N)
#        sbatch --array=0-15%4 05_SRC/hpc/slurm/embed_array.sbatch
#   3) phrase vectors (config/phrases.yaml must have status: final)
#        sbatch --time=00:30:00 --export=ALL,STEP=phrases 05_SRC/hpc/slurm/embed_array.sbatch
#   then the CPU audit: 05_SRC/hpc/slurm/embed_audit.sbatch
#
# Resumable at the chunk level: re-submitting a task skips finished chunks (chunk_<c>.json present).
# A task that hits its time limit or is requeued loses at most the chunk in progress.
#
#SBATCH --job-name=diss-embed
#SBATCH --output=05_SRC/hpc/logs/%x-%A_%a.out
#SBATCH --time=06:00:00            # TODO set from the sizing test (one year ~ 300k-500k windows)
#SBATCH --partition=gpu
#SBATCH --gres=gpu:lovelace_l40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=5960         # ~58 GB: weights are staged in RAM (16 GB) before moving to the GPU
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p 05_SRC/hpc/logs
export DISS_PROFILE=scrtp
module load PyTorch/2.0-Miniconda3-4.12.0-Python-3.11.3
source "$HOME/venvs/hansard-sec/bin/activate"
# Offline: compute jobs never contact Hugging Face; caches stay off the home directory.
export HF_HOME=/storage/politics/poukfr/diss_data/models/hf_home
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

STEP="${STEP:-shard}"
echo "commit: $(git rev-parse --short HEAD)  stage: 30_embed  step: ${STEP}  job: ${SLURM_JOB_ID}  task: ${SLURM_ARRAY_TASK_ID:-none}  restart: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

case "$STEP" in
  shard)
    if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        echo "shard step must be submitted as an array (--array=0-15%N)" >&2
        exit 2
    fi
    python 05_SRC/scripts/30_embed.py --step shard --shard "${SLURM_ARRAY_TASK_ID}" ${FORCE:+--force} ;;
  test)
    python 05_SRC/scripts/30_embed.py --step test --shard "${SHARD:-0}" --sweep "${SWEEP:?set SWEEP}" \
        --test-windows "${TEST_WINDOWS:-4000}" ;;
  phrases)
    python 05_SRC/scripts/30_embed.py --step phrases ;;
  *)
    echo "unknown STEP=${STEP}" >&2; exit 2 ;;
esac
