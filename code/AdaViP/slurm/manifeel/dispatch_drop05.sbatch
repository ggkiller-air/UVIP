#!/usr/bin/env bash
#SBATCH --partition=cpu
#SBATCH --account=yangyc
#SBATCH --qos=user_wangzihao
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=5-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
set -euo pipefail
exp=${1:?}
cd "$exp/source"
source scripts/manifeel/common.sh
activate_manifeel
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
trap 'scontrol requeue "$SLURM_JOB_ID"' USR1
"$MANIFEEL_PYTHON" -u "$exp/runtime/submit_drop05_tasks.py" "$exp" --watch &
wait "$!"
