#!/usr/bin/env bash
#SBATCH --partition=gpu,gpux
#SBATCH --account=yangyc
#SBATCH --qos=user_wangzihao
#SBATCH --gres=gpu:NVIDIAH200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=384G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
: "${L1D_SOURCE:?}" "${L1D_OUTPUT:?}" "${L1D_CONFIG:?}" "${L1D_MODE:?}"
[[ "$L1D_MODE" == smoke || "$L1D_MODE" == train ]] || exit 2
cd "$L1D_SOURCE"
source scripts/manifeel/common.sh
activate_manifeel
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONDONTWRITEBYTECODE=1 LC_RUNTIME_PROFILE=stage0
export TMPDIR="/public/home/wangzihao/.cache/l1d/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR" "$L1D_OUTPUT"
exec 9>"${L1D_OUTPUT}/training.lock"
flock -n 9 || exit 0
[[ ! -f "${L1D_OUTPUT}/COMPLETE.json" && ! -f "${L1D_OUTPUT}/SMOKE_PASS.json" ]] || exit 0
export ADAVIP_STOP_FILE="${L1D_OUTPUT}/STOP_REQUEST"
rm -f -- "$ADAVIP_STOP_FILE" "${L1D_OUTPUT}/SAFE_STOP.json"
sha256sum --check source.sha256 > "${L1D_OUTPUT}/source_check_${SLURM_JOB_ID}.log"
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
scontrol show job "$SLURM_JOB_ID" -dd
(
    while true; do
        date --iso-8601=seconds
        nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv,noheader
        sleep 60
    done
) >> "${L1D_OUTPUT}/gpu_${SLURM_JOB_ID}.log" 2>&1 &
monitor_pid=$!
"$MANIFEEL_PYTHON" -u scripts/manifeel/gpu_memory_floor.py \
    --output "${L1D_OUTPUT}/gpu_memory_floor" --parent-pid "$$" \
    >> "${L1D_OUTPUT}/gpu_memory_floor.log" 2>&1 9>&- &
memory_floor_pid=$!
trap 'kill "$monitor_pid" "$memory_floor_pid" 2>/dev/null || true; wait "$memory_floor_pid" 2>/dev/null || true' EXIT
trap 'printf "scheduler_signal\n" > "$ADAVIP_STOP_FILE"' USR1 TERM
arguments=(--config "$L1D_CONFIG")
if [[ "$L1D_MODE" == smoke ]]; then
    smoke_attempt="${L1D_OUTPUT}/attempt_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
    arguments+=(--preflight-only "output_dir=${smoke_attempt}" "runtime.archive_dir=${smoke_attempt}/archive")
else
    : "${L1D_GATE:?}"
    arguments+=(--smoke-gate "$L1D_GATE")
    if [[ -f "${L1D_OUTPUT}/checkpoints/latest.ckpt" ]]; then
        arguments+=("resume=${L1D_OUTPUT}/checkpoints/latest.ckpt")
    fi
fi
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores --unbuffered \
    bash scripts/manifeel/run_language_step.sh "$MANIFEEL_PYTHON" -u \
    scripts/manifeel/train_l1_dropout.py "${arguments[@]}" &
trainer_pid=$!
while true; do
    if wait "$trainer_pid"; then break; else result=$?; fi
    if kill -0 "$trainer_pid" 2>/dev/null; then continue; fi
    if [[ "$L1D_MODE" == smoke && -f "${smoke_attempt}/RETRY_PREFLIGHT" ]]; then
        scontrol requeue "$SLURM_JOB_ID"
        exit 0
    fi
    exit "$result"
done
if [[ "$L1D_MODE" == smoke ]]; then
    cp "${smoke_attempt}/SMOKE_PASS.json" "${L1D_OUTPUT}/SMOKE_PASS.json.partial"
    mv "${L1D_OUTPUT}/SMOKE_PASS.json.partial" "${L1D_OUTPUT}/SMOKE_PASS.json"
fi
if [[ "$L1D_MODE" == train && -f "${L1D_OUTPUT}/SAFE_STOP.json" && ! -f "${L1D_OUTPUT}/COMPLETE.json" ]]; then
    scontrol requeue "$SLURM_JOB_ID"
fi
