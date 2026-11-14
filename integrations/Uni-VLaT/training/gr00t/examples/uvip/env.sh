#!/usr/bin/env bash
# Override paths explicitly on another server. No credentials are required once assets exist.
export UVIP_REPO="${UVIP_REPO:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
export UVIP_PYTHON="${UVIP_PYTHON:-/data/wangzihao/conda_envs/univlat-gr00t/bin/python}"
export UVIP_DATA_ROOT="${UVIP_DATA_ROOT:-/data/wangzihao/datasets/Uni-VLaT/native/dataset/tasks}"
export UVIP_OUTPUT_ROOT="${UVIP_OUTPUT_ROOT:-/data/wangzihao/experiments/univlat_uvip/g1_three_tasks_v1}"
export UVIP_BASE_MODEL="${UVIP_BASE_MODEL:-/data/wangzihao/checkpoints/gr00t/GR00T-N1.7-3B}"
export GR00T_BACKBONE_NAME="${GR00T_BACKBONE_NAME:-/data/wangzihao/checkpoints/gr00t/Cosmos-Reason2-2B}"
export PYTHONPATH="$UVIP_REPO/training/gr00t${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/data/wangzihao/conda_envs/univlat-gr00t/ffmpeg-runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false ALBUMENTATIONS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
unset GROOT_SKIP_HF_MODEL_WEIGHTS
