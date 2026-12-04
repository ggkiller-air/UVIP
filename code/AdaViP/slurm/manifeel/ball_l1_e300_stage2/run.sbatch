#!/usr/bin/env bash
#SBATCH --account=yangyc
#SBATCH --qos=user_wangzihao
#SBATCH --partition=gpu,gpux
#SBATCH --gres=gpu:NVIDIAH200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
root=$1
mode=$2
out="$root/$mode"
exec 9>"$out/run.lock"
flock -n 9
[[ ! -s "$out/COMPLETE.json" ]] || exit 0
cd "$root/source"
source scripts/manifeel/common.sh
activate_manifeel
export ADAVIP_STOP_FILE="$out/stop_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
export TEACHER_AFFINITY_LOG="$out/workers_${SLURM_JOB_ID}.jsonl"
TMPDIR=$(mktemp -d "/dev/shm/bs-${UID}-${SLURM_JOB_ID}-XXXXXX")
export TMPDIR
trap 'rm -rf -- "$TMPDIR"' EXIT
trap 'touch "$ADAVIP_STOP_FILE"' USR1 TERM
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
if [[ "$mode" = labels ]]; then
  args=(-m scripts.manifeel.ball_l1_stage2_labels "$root")
else
  args=(-m scripts.manifeel.train_ball_l1_stage2 "$root" "$mode")
fi
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores --unbuffered bash scripts/manifeel/run_usb_uvip_step.sh "$MANIFEEL_PYTHON" -u "${args[@]}" &
pid=$!
while true; do
    if wait "$pid"; then result=0; break; else result=$?; fi
    kill -0 "$pid" 2>/dev/null || break
done
if [[ -s "$out/COMPLETE.json" && "$result" == 0 ]]; then exit 0; fi
if [[ -f "$ADAVIP_STOP_FILE" ]]; then scontrol requeue "$SLURM_JOB_ID"; exit 0; fi
exit "$((result == 0 ? 1 : result))"
