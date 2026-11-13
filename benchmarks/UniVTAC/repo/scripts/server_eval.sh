#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: bash scripts/server_eval.sh GPU_ID [TASK_NAME TASK_CONFIG DEPLOY_CONFIG] [eval_policy.py options]" >&2
    exit 2
fi
gpu_id="$1"
shift
if [[ ! "$gpu_id" =~ ^[0-9]+$ ]]; then
    echo "GPU_ID must be a single physical GPU index." >&2
    exit 2
fi
task_name=lift_can
task_config=demo
deploy_config=ACT/deploy_release_lift_can
if [[ $# -gt 0 && "$1" != --* ]]; then
    if [[ $# -lt 3 || "$2" == --* || "$3" == --* ]]; then
        echo "Provide TASK_NAME, TASK_CONFIG and DEPLOY_CONFIG together." >&2
        exit 2
    fi
    task_name="$1"
    task_config="$2"
    deploy_config="$3"
    shift 3
fi
source "$(dirname "${BASH_SOURCE[0]}")/server_env.sh"
if [[ -n "${UNIVTAC_NUM_THREADS:-}" ]]; then
    if [[ ! "$UNIVTAC_NUM_THREADS" =~ ^[1-9][0-9]*$ ]]; then
        echo "UNIVTAC_NUM_THREADS must be a positive integer." >&2
        exit 2
    fi
    export OMP_NUM_THREADS="$UNIVTAC_NUM_THREADS" MKL_NUM_THREADS="$UNIVTAC_NUM_THREADS" OPENBLAS_NUM_THREADS="$UNIVTAC_NUM_THREADS"
fi
ulimit -n 65535
cd "$UNIVTAC_ROOT"
if ! ffmpeg -hide_banner -encoders 2>/dev/null | grep 'libx264' >/dev/null; then
    echo "ffmpeg with libx264 is required for evaluation videos." >&2
    exit 1
fi
available_kib="$(df -Pk "$UNIVTAC_ROOT" | awk 'NR == 2 {print $4}')"
min_disk_gib="${UNIVTAC_MIN_DISK_GIB:-100}"
if [[ ! "$min_disk_gib" =~ ^[1-9][0-9]*$ ]]; then
    echo "UNIVTAC_MIN_DISK_GIB must be a positive integer." >&2
    exit 2
fi
if (( available_kib < min_disk_gib * 1024 * 1024 )); then
    echo "Less than ${min_disk_gib} GiB free; refusing to start evaluation." >&2
    exit 1
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "CUDA_VISIBLE_DEVICES is already set; use an unmasked shell and pass a physical GPU index." >&2
    exit 1
fi
available_mib="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, -v gpu="$gpu_id" '$1 + 0 == gpu {gsub(/ /, "", $2); print $2}')"
if [[ ! "$available_mib" =~ ^[0-9]+$ ]] || (( available_mib < 12000 )); then
    echo "GPU $gpu_id has less than 12000 MiB free or is unavailable; refusing to start." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu_id"
kit_args="--allow-root --/renderer/activeGpu=$gpu_id --/renderer/multiGpu/enabled=false"
if [[ -n "${UNIVTAC_SIM_THREADS:-}" ]]; then
    if [[ ! "$UNIVTAC_SIM_THREADS" =~ ^[1-9][0-9]*$ ]]; then
        echo "UNIVTAC_SIM_THREADS must be a positive integer." >&2
        exit 2
    fi
    kit_args+=" --/plugins/carb.tasking.plugin/threadCount=$UNIVTAC_SIM_THREADS --/persistent/physics/numThreads=$UNIVTAC_SIM_THREADS --/plugins/omni.tbb.globalcontrol/maxThreadCount=$UNIVTAC_SIM_THREADS"
fi
exec python scripts/eval_policy.py "$task_name" "$task_config" "$deploy_config" \
    --headless --livestream 0 --kit_args="$kit_args" --device cuda:0 "$@"
