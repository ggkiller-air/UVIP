#!/usr/bin/env bash
set -euo pipefail
physical_gpu="$1"
shift
source /root/Project/UVIP/benchmarks/Tabero/deployment/scripts/sim_env.sh
gpu_uuid=$(nvidia-smi --id="$physical_gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
export PYTHONPATH="/root/Project_archive/AdaViP_rollout_20261103${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
exec python -u /root/Project_archive/AdaViP_rollout_20261103/scripts/tabero/eval_l1.py \
  --tabero-root /root/Project/UVIP/benchmarks/Tabero/deployment/Tabero \
  --language-model /data/wangzihao/checkpoints/clip-vit-base-patch32 \
  --renderer-gpu "$physical_gpu" "$@"
