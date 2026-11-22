#!/usr/bin/env bash
# One array element per task; each worker sees exactly one allocated H200.
#SBATCH --partition=gpu,gpux
#SBATCH --gres=gpu:NVIDIAH200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
run_root="${1:?run root}"
task_mode="${2:?preflight or train}"
tasks=(insert_hole insert_tube lift_bottle lift_can pull_out_key put_bottle_in_shelf)
task="${tasks[${SLURM_ARRAY_TASK_ID:?}]}"
output="$run_root/tasks/$task"
export SIMPLETOUCH_SOURCE="$run_root/source"
export SIMPLETOUCH_NATIVE="$SIMPLETOUCH_SOURCE/native"
source "$SIMPLETOUCH_SOURCE/scripts/simpletouch/env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export UVIP_STOP_FILE="$output/stop_${SLURM_JOB_ID}.txt"
mkdir -p "$output"
lock_dir="$output/run.lock.d"
# Atomic directory creation works on shared storage even when flock returns ENOLCK.
if ! mkdir "$lock_dir"; then
    echo "Run lock exists: $lock_dir; inspect its owner before retrying" >&2
    exit 1
fi
printf '%s %s %s\n' "$SLURM_JOB_ID" "${SLURM_RESTART_COUNT:-0}" "$(hostname)" > "$lock_dir/owner"
release_lock() { rm -f -- "$lock_dir/owner"; rmdir -- "$lock_dir"; }
trap release_lock EXIT
if [[ "$task_mode" == train && -f "$output/COMPLETE.json" ]]; then exit 0; fi
rm -f -- "$UVIP_STOP_FILE"
cd "$SIMPLETOUCH_SOURCE"
sha256sum --check source.sha256 > "$output/source_check_${SLURM_JOB_ID}.log"
array_element="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
scontrol show job "$array_element" -dd
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
"$SIMPLETOUCH_PYTHON" - <<'PY'
import os,torch
assert torch.cuda.device_count()==1
assert 'H200' in torch.cuda.get_device_name(0)
print({'device':torch.cuda.get_device_name(0),'affinity':sorted(os.sched_getaffinity(0))},flush=True)
PY
mkdir -p "$output/memory_floor"
guard=$(mktemp -d "$output/memory_floor/${SLURM_JOB_ID}.attempt.XXXXXX")
compile_cache=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/simpletouch-${SLURM_JOB_ID}.XXXXXX")
export TORCHINDUCTOR_CACHE_DIR="$compile_cache/inductor"
export TRITON_CACHE_DIR="$compile_cache/triton"
"$SIMPLETOUCH_PYTHON" "$SIMPLETOUCH_SOURCE/scripts/manifeel/gpu_memory_floor.py" \
    --output "$guard" --lock-dir "/dev/shm/uvip-${UID}-${SLURM_JOB_ID}-memory-floor" \
    --expected-devices 1 --parent-pid "$$" > "$guard/holder.log" 2>&1 &
holder=$!
runner=''
cleanup() {
    kill "$holder" 2>/dev/null || true
    wait "$holder" 2>/dev/null || true
    rm -rf -- "$compile_cache"
    release_lock
}
stop_job() { touch "$UVIP_STOP_FILE"; }
trap cleanup EXIT
trap stop_job USR1 TERM
for attempt in $(seq 1 60); do
    kill -0 "$holder" 2>/dev/null || { cat "$guard/holder.log"; exit 1; }
    [[ ! -f "$guard/status.json" ]] || break
    sleep 1
done
[[ -f "$guard/status.json" ]] || exit 1
"$SIMPLETOUCH_PYTHON" - "$guard/status.json" <<'PY'
import json,sys
state=json.load(open(sys.argv[1]))
assert state['event']=='memory_floor'
assert all(device['used_fraction']>.15 for device in state['devices']), state
print({'memory_floor_verified':state['devices']},flush=True)
PY
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores --unbuffered \
    bash "$SIMPLETOUCH_SOURCE/scripts/simpletouch/task_worker.sh" "$output/config.json" "$task_mode" &
runner=$!
result=0
while true; do
    if wait "$runner"; then result=0; break; else result=$?; fi
    kill -0 "$runner" 2>/dev/null || break
done
if [[ -f "$UVIP_STOP_FILE" ]]; then
    scontrol requeue "$array_element"
else
    exit "$result"
fi
