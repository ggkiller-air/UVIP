#!/usr/bin/env bash
#SBATCH --partition=cpu
#SBATCH --account=yangyc
#SBATCH --qos=user_wangzihao
#SBATCH --job-name=bs_E300_cpu_watch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=5-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
set -eu
python3 -u monitor/watch.py &
watch_pid=$!
trap 'kill -TERM "$watch_pid" 2>/dev/null || true; wait "$watch_pid" || true; scontrol requeue "$SLURM_JOB_ID"; exit' USR1
wait "$watch_pid"
