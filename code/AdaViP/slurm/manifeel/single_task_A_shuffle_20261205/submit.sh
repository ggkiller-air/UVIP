#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root"
exec 8>evidence/submit.lock
flock -x 8
for task in "$@"; do
    [[ ! -s "$task/job.id" ]] || continue
    test -s "$task/input_check.json"
    sha256sum --quiet --check "$task/files.sha256"
    sha256sum --quiet --check evidence/launch.sha256
    id=$(sbatch --parsable --account=yangyc --qos=user_wangzihao --partition=gpu,gpux --time=2-00:00:00 --job-name="shuffle_${task}" --output="$root/$task/train/slurm-%j.log" "$root/train.sbatch" "$root" "$task")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]]
    echo "$id" > "$task/job.id"
    scontrol show job "$id" -dd > "$task/submitted.txt"
    echo "$task $id"
done
