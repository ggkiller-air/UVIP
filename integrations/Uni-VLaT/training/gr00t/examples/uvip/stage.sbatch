#!/usr/bin/env bash
#SBATCH --job-name=univlat_uvip
#SBATCH --partition=gpu,gpux
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
config="${1:?recipe required}"
stage="${2:?stage required}"
script_dir="${UVIP_REPO:?set frozen source root}/training/gr00t/examples/uvip"
source "$script_dir/env.sh"
mkdir -p "$UVIP_OUTPUT_ROOT/locks"
exec 9>"$UVIP_OUTPUT_ROOT/locks/$(basename "$config" .json)-$stage.lock"
flock -n 9 || { echo 'This recipe/stage is already running'; exit 1; }
scontrol show job "$SLURM_JOB_ID" -dd
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
export UVIP_STOP_FILE="$UVIP_OUTPUT_ROOT/locks/$(basename "$config" .json)-$stage.stop"
rm -f -- "$UVIP_STOP_FILE"
trap 'touch "$UVIP_STOP_FILE"' USR1
bash "$script_dir/run_stage.sh" "$config" "$stage" &
child=$!
result=0
while true; do
  wait "$child" && result=0 || result=$?
  kill -0 "$child" 2>/dev/null || break
done
if [[ -f "$UVIP_STOP_FILE" && "$result" -eq 0 ]]; then
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
exit "$result"
