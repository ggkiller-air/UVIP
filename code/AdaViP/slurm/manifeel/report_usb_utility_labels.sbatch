#!/usr/bin/env bash
#SBATCH --partition=cpu
#SBATCH --account=overload
#SBATCH --qos=overload
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
: "${LABEL_EXPERIMENT:?}"
cd "$LABEL_EXPERIMENT/source"
source scripts/manifeel/common.sh
activate_manifeel
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9>"$LABEL_EXPERIMENT/comparison/report.lock"
flock -n 9 || exit 1
sha256sum --check source.sha256 > "$LABEL_EXPERIMENT/comparison/source_check_${SLURM_JOB_ID}.log"
exec "$MANIFEEL_PYTHON" -u -m scripts.manifeel.report_usb_utility_labels --experiment "$LABEL_EXPERIMENT"
