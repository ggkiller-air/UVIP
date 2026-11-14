#!/usr/bin/env bash
#SBATCH --job-name=uvip_taconly_smoke
#SBATCH --partition=gpu,gpux
#SBATCH --account=overload
#SBATCH --qos=overload
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=02:00:00
set -euo pipefail
script_dir="${UVIP_REPO:?frozen source required}/training/gr00t/examples/uvip"
source "$script_dir/env.sh"
scontrol show job "$SLURM_JOB_ID" -dd
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
export UVIP_GPUS=4
for route in gr00t_native gr00t_taconly; do
  config="$script_dir/taconly/sweep_${route}_uvip.json"
  for stage in teacher labels student; do
    bash "$script_dir/run_stage.sh" "$config" "$stage" --smoke --smoke-gpus 4
  done
  bash "$script_dir/run_stage.sh" "$config" student --smoke --smoke-gpus 4 --resume-smoke
  "$UVIP_PYTHON" -m gr00t.uvip.verify --root "$UVIP_OUTPUT_ROOT/sweep_${route}_uvip/smoke" \
    --backbone "$GR00T_BACKBONE_NAME" --smoke
done
