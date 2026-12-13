#!/bin/bash
# LLM coders for the validation sample (decision log 2026-12-13), on Blythe GPUs.
#
# Each job builds its own vLLM environment and downloads the pinned weights to the GPU node's local disk
# (/tmp, 2.6 TB, outside the share quota), checks them against the published SHA-256 hashes, and deletes
# everything when it ends. Nothing large is written to the share or the home directory.
#
# Run from the repo root on Blythe (/springbrook/share/soc/poukfr/dissertation):
#   0) probe: what a GPU node offers (local disk, internet, driver); no model is loaded
#        sbatch --time=00:05:00 --gres=gpu:lovelace_l40:1 --cpus-per-task=2 --mem=8G --export=ALL,STEP=probe 05_SRC/hpc/slurm/llm_coders.sbatch
#   1) fit test, synthetic items only. The two 31-32B models need two GPUs each (array tasks 0 = olmo,
#      1 = gemma); Ministral needs one, so it is submitted on its own with a third of a node.
#        sbatch --array=0-1 --export=ALL,STEP=fit 05_SRC/hpc/slurm/llm_coders.sbatch
#        sbatch --gres=gpu:lovelace_l40:1 --cpus-per-task=8 --mem=48G --export=ALL,STEP=fit,MODEL=ministral 05_SRC/hpc/slurm/llm_coders.sbatch
#      one of the large models again:  sbatch --export=ALL,STEP=fit,MODEL=gemma 05_SRC/hpc/slurm/llm_coders.sbatch
#      Reports: 05_SRC/hpc/logs/llm_fit/fit-<model>-<job>.json and freeze-<job>.txt (pip freeze).
#      The Python step is capped at 45 min (a hang ends there); to change it, add FIT_TIMEOUT=60m to --export.
#      Two-GPU communication goes through host memory (params: validation.llm.tensor_parallel_comm).
#
# Courtesy on shared nodes: the job's folder on /tmp is removed when the job ends, fails, is cancelled or
# hits its time limit; at start, the job also removes any folder left by one of this user's earlier
# diss-llm jobs that Slurm no longer lists as running (e.g. after a node crash).
#
#SBATCH --job-name=diss-llm
#SBATCH --output=05_SRC/hpc/logs/%x-%j.out
#SBATCH --time=01:30:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:lovelace_l40:2     # the 31-32B models need two L40s in bf16 (ministral: override to 1, above)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p 05_SRC/hpc/logs

STEP="${STEP:-probe}"
echo "commit: $(git rev-parse --short HEAD)  stage: llm_coders  step: ${STEP}  job: ${SLURM_JOB_ID}  task: ${SLURM_ARRAY_TASK_ID:-none}  node: $(hostname)"

case "$STEP" in
  probe)
    echo "--- GPU and driver"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
    nvidia-smi | grep -o "CUDA Version: [0-9.]*" || true
    echo "--- OS and C library (vLLM wheels need a recent glibc)"
    grep -E '^(NAME|VERSION)=' /etc/os-release || true
    ldd --version 2>&1 | head -1
    echo "--- node-local disk (somewhere to put weights outside the share quota?)"
    echo "TMPDIR=${TMPDIR:-unset}"
    df -h /tmp /dev/shm ${TMPDIR:+"$TMPDIR"} 2>&1
    ls -d /scratch* /local* /localscratch* /data* 2>/dev/null || echo "no /scratch, /local or /data directories"
    echo "--- memory and CPUs on the node"
    free -g | head -2
    nproc
    echo "--- internet from the GPU node (can a job download weights itself?)"
    # any HTTP code means the site is reachable; "unreachable" means no outbound internet
    curl -sS -m 20 -o /dev/null -w "huggingface.co: HTTP %{http_code}\n" https://huggingface.co || echo "huggingface.co: unreachable"
    curl -sS -m 20 -o /dev/null -w "pypi.org: HTTP %{http_code}\n" https://pypi.org/simple/vllm/ || echo "pypi.org: unreachable"
    echo "--- CUDA and Python modules"
    module -t avail 2>&1 | grep -i -E '^(cuda|python)' | head -20 || true
    echo "--- share quota (group soc)"
    mmlsquota --block-size auto 2>&1 | head -8 || true
    echo "probe done" ;;

  fit)
    set -e
    MODELS=(olmo gemma)                   # array tasks: the two-GPU models; ministral only via MODEL=
    if [[ -n "${MODEL:-}" ]]; then KEY="$MODEL"
    elif [[ -n "${SLURM_ARRAY_TASK_ID:-}" && "$SLURM_ARRAY_TASK_ID" -lt "${#MODELS[@]}" ]]; then
        KEY="${MODELS[$SLURM_ARRAY_TASK_ID]}"
    else echo "submit with --array=0-1 (olmo, gemma), or set MODEL=ministral with one GPU" >&2; exit 2; fi
    NGPU=$(nvidia-smi -L | wc -l)
    if [[ "$KEY" == ministral && "$NGPU" -gt 1 ]]; then
        echo "ministral uses one GPU but $NGPU are allocated: resubmit with --gres=gpu:lovelace_l40:1" >&2; exit 2
    fi

    # Remove folders left on this node by this user's earlier diss-llm jobs that are no longer running
    # (normally there are none). Only folders the user owns; nothing is removed if squeue fails.
    if running=$(squeue -h -u "$USER" -o %A 2>/dev/null); then
        for d in "${TMPDIR:-/tmp}"/diss-llm-*; do
            [[ -d "$d" && -O "$d" ]] || continue
            id="${d##*/diss-llm-}"
            if ! grep -qx "$id" <<<"$running"; then echo "removing leftover $d (job $id is not running)"; rm -rf "$d"; fi
        done
    fi

    # Everything large lives in a job-specific directory on the node's local disk. It is removed when the
    # job ends for any reason: normal exit, error, scancel or time limit (Slurm sends TERM first).
    JOBTMP="${TMPDIR:-/tmp}/diss-llm-${SLURM_JOB_ID}"
    mkdir -p "$JOBTMP"
    trap 'rm -rf "$JOBTMP"' EXIT
    trap 'echo "job signalled: cleaning up $JOBTMP" >&2; exit 143' TERM
    trap 'exit 130' INT
    export XDG_CACHE_HOME="$JOBTMP/cache" PIP_CACHE_DIR="$JOBTMP/cache/pip" HF_HOME="$JOBTMP/hf"
    export VLLM_CACHE_ROOT="$JOBTMP/cache/vllm" TRITON_CACHE_DIR="$JOBTMP/cache/triton"
    export TORCHINDUCTOR_CACHE_DIR="$JOBTMP/cache/inductor" VLLM_WORKER_MULTIPROC_METHOD=spawn
    export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
    # Live logs (Python buffers output written to a file), and NCCL's start-up report (which link the two
    # GPUs use). The two-GPU settings themselves come from params (tensor_parallel_comm, set in llm.py).
    export PYTHONUNBUFFERED=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT

    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
    df -h "$JOBTMP" | tail -1
    module load Python/3.11.3-GCCcore-12.3.0
    python -m venv "$JOBTMP/venv"
    source "$JOBTMP/venv/bin/activate"
    # Install from the lock file (the fit test's pip freeze) when it exists, otherwise from the short list.
    REQ=05_SRC/hpc/env/llm_requirements.lock.txt
    [[ -f "$REQ" ]] || REQ=05_SRC/hpc/env/llm_requirements.txt
    t0=$SECONDS
    pip install --quiet --upgrade pip
    pip install --quiet -r "$REQ"
    echo "environment built in $((SECONDS - t0)) s from $REQ"
    mkdir -p 05_SRC/hpc/logs/llm_fit
    FREEZE="05_SRC/hpc/logs/llm_fit/freeze-${SLURM_JOB_ID}.txt"
    pip freeze > "$FREEZE"
    if [[ "$REQ" == *.lock.txt ]]; then   # the built environment must be exactly the locked one
        if diff <(grep -v '^#' "$REQ" | sort) <(sort "$FREEZE") >&2; then
            echo "environment matches the lock file"
        else
            echo "environment differs from the lock file (differences above): stopping" >&2; exit 3
        fi
    fi

    # Time cap on the Python step (download, hashing, load, two passes): a hang ends here, not at the
    # job's time limit. The fit test took 12 min for Ministral; the 31-32B models reached the load in 14.
    rc=0                                  # set -e is on: capture the exit code instead of stopping here
    timeout --signal=TERM --kill-after=2m "${FIT_TIMEOUT:-45m}" \
        env PYTHONPATH=05_SRC/src python 05_SRC/scripts/61_llm_code.py --step fit --model "$KEY" \
        --workdir "$JOBTMP" --out "05_SRC/hpc/logs/llm_fit/fit-${KEY}-${SLURM_JOB_ID}.json" || rc=$?
    [ "$rc" -eq 124 ] && echo "fit step stopped by the ${FIT_TIMEOUT:-45m} time cap" >&2
    echo "fit done (exit $rc)"
    exit "$rc" ;;

  *)
    echo "unknown STEP=${STEP}" >&2; exit 2 ;;
esac
