#!/usr/bin/env bash
#SBATCH --partition=gpu,gpux
#SBATCH --account=yangyc
#SBATCH --qos=user_wangzihao
#SBATCH --gres=gpu:NVIDIAH200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
: "${USB_SOURCE:?}"
: "${USB_OUTPUT:?}"
: "${USB_VARIANT:?}"
: "${USB_MODE:?}"
[[ "$USB_MODE" == smoke || "$USB_MODE" == train ]] || exit 2
cd "$USB_SOURCE"
source scripts/manifeel/common.sh
activate_manifeel
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="/public/home/wangzihao/.cache/usb/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR" "$USB_OUTPUT"
exec 9>"${USB_OUTPUT}/training.lock"
flock -n 9 || exit 0
done_marker=COMPLETE.json
[[ "$USB_MODE" != smoke ]] || done_marker=PASS.json
[[ ! -f "${USB_OUTPUT}/$done_marker" ]] || exit 0
export ADAVIP_STOP_FILE="${USB_OUTPUT}/STOP_REQUEST"
export TEACHER_AFFINITY_LOG="${USB_OUTPUT}/worker_affinity_${SLURM_JOB_ID}.jsonl"
rm -f -- "$ADAVIP_STOP_FILE" "${USB_OUTPUT}/SAFE_STOP.json"
sha256sum --check source.sha256 > "${USB_OUTPUT}/source_check_${SLURM_JOB_ID}.log"
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
scontrol show job "$SLURM_JOB_ID" -dd
(
    while true; do
        date --iso-8601=seconds
        nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv,noheader
        sleep 60
    done
) >> "${USB_OUTPUT}/gpu_${SLURM_JOB_ID}.log" 2>&1 &
monitor_pid=$!
"$MANIFEEL_PYTHON" -u scripts/manifeel/gpu_memory_floor.py \
    --output "${USB_OUTPUT}/gpu_memory_floor" --parent-pid "$$" \
    >> "${USB_OUTPUT}/gpu_memory_floor.log" 2>&1 9>&- &
memory_floor_pid=$!
trap 'kill "$monitor_pid" "$memory_floor_pid" 2>/dev/null || true; wait "$memory_floor_pid" 2>/dev/null || true' EXIT
trap 'printf "scheduler_signal\n" > "$ADAVIP_STOP_FILE"' USR1 TERM
arguments=(--variant "$USB_VARIANT" --rate "${USB_RATE:?}" --output "$USB_OUTPUT")
if [[ "$USB_MODE" == smoke ]]; then
    arguments+=(--smoke)
else
    : "${USB_RATE:?}" "${USB_GATE:?}" "${USB_ARCHIVE:?}"
    arguments+=(--gate "$USB_GATE" --archive "$USB_ARCHIVE")
fi
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores --unbuffered \
    bash scripts/manifeel/run_usb_uvip_step.sh "$MANIFEEL_PYTHON" -u \
    -m scripts.manifeel.train_usb_uvip "${arguments[@]}" &
trainer_pid=$!
while true; do
    if wait "$trainer_pid"; then break; else result=$?; fi
    if kill -0 "$trainer_pid" 2>/dev/null; then continue; fi
    exit "$result"
done
if [[ "$USB_MODE" == train && -f "${USB_OUTPUT}/SAFE_STOP.json" && ! -f "${USB_OUTPUT}/COMPLETE.json" ]]; then
    scontrol requeue "$SLURM_JOB_ID"
fi

if [[ "$USB_MODE" == smoke ]]; then
    [[ -f "${USB_OUTPUT}/PASS.json" ]] || exit 1
fi
