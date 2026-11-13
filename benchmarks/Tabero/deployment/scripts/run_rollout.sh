#!/usr/bin/env bash
set -euo pipefail
prompt_adverb="$1"
rollout_name="$2"
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/sim_env.sh"
source scripts/tools/set_replay_env.sh inference
echo "$rollout_name" > "$TABERO_DEPLOY/logs/phase.txt"
python -u scripts/tools/run_task_evaluations.py \
  --policy-model openpi --control-mode tactile \
  --server-host 127.0.0.1 --server-port 18018 --sim-device cuda:0 \
  --sim-kit-args="--/renderer/activeGpu=${TABERO_RENDERER_GPU:-0} --/renderer/multiGpu/enabled=false" \
  --task-suites libero_object --task-ids 0 --use-tabero-tasks \
  --num-total-experiments 1 \
  --hdf5-folder benchmarks/datasets/libero/assembled_hdf5 --require-hdf5 \
  --prompt-adverbs "$prompt_adverb" --record-step-traces --record-videos \
  --output-dir "$TABERO_DEPLOY/artifacts/$rollout_name" --headless
