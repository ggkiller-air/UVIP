#!/usr/bin/env bash
#SBATCH --job-name=uvip_lst_smoke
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
mkdir -p "$UVIP_OUTPUT_ROOT/locks"
exec 9>"$UVIP_OUTPUT_ROOT/locks/pretrained-smoke.lock"
flock -n 9 || { echo 'Archived Teacher smoke is already running'; exit 1; }
for config in "$script_dir"/pretrained/*.json; do
  name="$(basename "$config" .json)"
  root="$UVIP_OUTPUT_ROOT/$name/smoke"
  mkdir -p "$root"
  bash "$script_dir/run_stage.sh" "$config" labels --smoke --smoke-gpus 4 2>&1 | tee -a "$root/labels.log"
  bash "$script_dir/run_stage.sh" "$config" student --smoke --smoke-gpus 4 2>&1 | tee -a "$root/student_train.log"
  bash "$script_dir/run_stage.sh" "$config" student --smoke --smoke-gpus 4 --resume-smoke 2>&1 | tee -a "$root/student_resume.log"
  "$UVIP_PYTHON" -m gr00t.uvip.verify_pretrained --root "$root" --config "$config" --backbone "$GR00T_BACKBONE_NAME"
done
