#!/usr/bin/env bash
#SBATCH --partition=gpu,gpux
#SBATCH --gres=gpu:NVIDIAH200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
root=${1:?}
task=${2:?}
stage=${3:?}
out="$root/$task/$stage"
marker="$out/COMPLETE.json"
case "$stage" in
    smoke) marker="$out/PASS.json" ;;
    reference) marker="$root/$task/contract.json" ;;
esac
[[ ! -s "$marker" ]] || exit 0
cd "$root/source"
source scripts/manifeel/common.sh
activate_manifeel
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NUMPY_MADVISE_HUGEPAGE=0
export TEACHER_AFFINITY_LOG="$out/workers_${SLURM_JOB_ID}.jsonl"
TMPDIR=$(mktemp -d "/dev/shm/mf05-${UID}-${SLURM_JOB_ID}-XXXXXX")
export TMPDIR
trap 'rm -rf -- "$TMPDIR"' EXIT
export ADAVIP_STOP_FILE="$out/stop_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
lock="$out/run.lock"
# The submission registry binds one scheduler job ID to each output. A requeue
# retains that ID and starts only after its prior allocation has terminated.
if ! mkdir "$lock"; then
    [[ "$(cat "$lock/owner")" == "$SLURM_JOB_ID" ]] || exit 1
fi
echo "$SLURM_JOB_ID" > "$lock/owner"
trap 'rm -f "$lock/owner"; rmdir "$lock"; rm -rf -- "$TMPDIR"' EXIT
trap 'touch "$ADAVIP_STOP_FILE"' USR1 TERM
scontrol show job "$SLURM_JOB_ID" -dd
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
guard="$out/memory_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
"$MANIFEEL_PYTHON" -u scripts/manifeel/gpu_memory_floor.py --output "$guard" \
    --lock-dir "$TMPDIR" --parent-pid "$$" > "$out/floor_${SLURM_JOB_ID}.log" 2>&1 &
holder=$!
trap 'kill "$holder" 2>/dev/null || true; wait "$holder" || true; rm -f "$lock/owner"; rmdir "$lock"; rm -rf -- "$TMPDIR"' EXIT
sha256sum --quiet --check source.sha256
for attempt in $(seq 1 120); do
    kill -0 "$holder" || exit 1
    [[ ! -s "$guard/status.json" ]] || break
    sleep 1
done
[[ -s "$guard/status.json" ]]
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores --unbuffered \
    bash scripts/manifeel/run_usb_uvip_step.sh "$MANIFEEL_PYTHON" -u -m scripts.manifeel.run_drop05_task \
    "$root" "$task" "$stage" &
pid=$!
while true; do
    if wait "$pid"; then result=0; break; else result=$?; fi
    kill -0 "$pid" 2>/dev/null || break
done
if [[ -s "$marker" && "$result" == 0 ]]; then exit 0; fi
if [[ -f "$ADAVIP_STOP_FILE" ]]; then scontrol requeue "$SLURM_JOB_ID"; exit 0; fi
exit "$((result == 0 ? 1 : result))"
