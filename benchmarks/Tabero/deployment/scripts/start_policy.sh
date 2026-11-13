#!/usr/bin/env bash
set -euo pipefail
source /root/Project/UVIP/benchmarks/Tabero/deployment/scripts/model_env.sh
export TABERO_POLICY_RECORD_DIR="${TABERO_POLICY_RECORD_DIR:-$TABERO_DEPLOY/artifacts/server/live_records_$(date -u +%Y%m%d_%H%M%S)}"
exec python -u scripts/serve_policy.py --port 18018 --record policy:checkpoint \
  --policy.config=pi0_lora_tacfield_tabero \
  --policy.dir="$TABERO_RUNTIME/data/teacher/checkpoints/pi0_lora_tacfield_tabero/pi0_lora_tacfield_tabero/49999"
