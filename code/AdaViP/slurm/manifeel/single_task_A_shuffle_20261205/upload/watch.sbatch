#!/bin/bash
#SBATCH --account=yangyc
#SBATCH --qos=user_wangzihao
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=5-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
trap 'scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
/public/home/wangzihao/.local/miniforge3/bin/python -Bu watch.py &
pid=$!
wait "$pid"
