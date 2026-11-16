#!/usr/bin/env bash
#SBATCH --partition=gpu,gpux
#SBATCH --account=overload
#SBATCH --qos=overload
#SBATCH --gres=gpu:NVIDIAH200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
: "${LABEL_EXPERIMENT:?}" "${LABEL_MODE:?}" "${LABEL_OUTPUT:?}"
cd "$LABEL_EXPERIMENT/source"
source scripts/manifeel/common.sh
activate_manifeel
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="/public/home/wangzihao/.cache/usb_labels/${SLURM_JOB_ID}"
export ADAVIP_STOP_FILE="$LABEL_OUTPUT/STOP_REQUEST"
mkdir -p "$TMPDIR" "$LABEL_OUTPUT"
exec 9>"$LABEL_OUTPUT/job.lock"
flock -n 9 || exit 1
[[ ! -f "$LABEL_OUTPUT/COMPLETE.json" && ! -f "$LABEL_OUTPUT/PASS.json" ]] || exit 0
rm -f "$ADAVIP_STOP_FILE" "$LABEL_OUTPUT/SAFE_STOP.json"
sha256sum --check source.sha256 > "$LABEL_OUTPUT/source_check_${SLURM_JOB_ID}.log"
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
scontrol show job "$SLURM_JOB_ID" -dd
"$MANIFEEL_PYTHON" -u scripts/manifeel/gpu_memory_floor.py --output "$LABEL_OUTPUT/gpu_memory_floor" \
    --parent-pid "$$" >> "$LABEL_OUTPUT/gpu_memory_floor.log" 2>&1 9>&- &
holder=$!
trap 'kill "$holder" 2>/dev/null || true; wait "$holder" 2>/dev/null || true' EXIT
trap 'touch "$ADAVIP_STOP_FILE"' USR1 TERM
args=(--experiment "$LABEL_EXPERIMENT" --mode "$LABEL_MODE")
[[ "$LABEL_MODE" != generate ]] || args+=(--rate "${LABEL_RATE:?}")
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores --unbuffered \
    "$MANIFEEL_PYTHON" -u -m scripts.manifeel.generate_usb_utility_labels "${args[@]}" &
worker=$!
while true; do
    if wait "$worker"; then break; else result=$?; fi
    if kill -0 "$worker" 2>/dev/null; then continue; fi
    exit "$result"
done
if [[ ! -f "$LABEL_OUTPUT/COMPLETE.json" && ! -f "$LABEL_OUTPUT/PASS.json" ]]; then
    [[ -f "$ADAVIP_STOP_FILE" || -f "$LABEL_OUTPUT/SAFE_STOP.json" ]] || exit 1
    scontrol requeue "$SLURM_JOB_ID"
fi
