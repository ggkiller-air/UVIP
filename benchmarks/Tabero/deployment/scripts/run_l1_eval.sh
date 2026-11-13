#!/usr/bin/env bash
set -euo pipefail
physical_gpu="$1"
shift
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/sim_env.sh"
gpu_uuid=$(nvidia-smi --id="$physical_gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
: "${TABERO_L1_SOURCE:?Set TABERO_L1_SOURCE to the retained AdaViP rollout source containing scripts/tabero/eval_l1.py}"
export PYTHONPATH="${TABERO_L1_SOURCE}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
exec python -u "${TABERO_L1_SOURCE}/scripts/tabero/eval_l1.py" \
  --tabero-root "${TABERO_DEPLOY}/Tabero" \
  --language-model /data/wangzihao/checkpoints/clip-vit-base-patch32 \
  --renderer-gpu "$physical_gpu" "$@"
