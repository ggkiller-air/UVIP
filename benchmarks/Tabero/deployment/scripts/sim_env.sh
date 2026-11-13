#!/usr/bin/env bash
export TABERO_DEPLOY=/root/Project/UVIP/benchmarks/Tabero/deployment
export TABERO_RUNTIME=/data/wangzihao/tabero_rtx
source "$TABERO_RUNTIME/envs/sim/bin/activate"
export LD_LIBRARY_PATH="$TABERO_RUNTIME/syslibs:$TABERO_RUNTIME/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$TABERO_RUNTIME/driver/nvidia_icd.json"
export XDG_CACHE_HOME="$TABERO_RUNTIME/cache"
export CUDA_CACHE_PATH="$TABERO_RUNTIME/cache/cuda"
export XDG_RUNTIME_DIR="$TABERO_RUNTIME/tmp/xdg"
export HF_HOME="$TABERO_RUNTIME/cache/huggingface"
export HF_ENDPOINT=https://hf-mirror.com
export TMPDIR="$TABERO_RUNTIME/tmp"
export PATH="$TABERO_RUNTIME/bin:$PATH"
export TABERO_FFMPEG="$TABERO_RUNTIME/bin/ffmpeg"
export UV_CACHE_DIR="$TABERO_RUNTIME/cache/uv"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMNI_KIT_ACCEPT_EULA=YES
export TABERO_LIBERO_ONLY=1
export TABERO_FAST_EXIT=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-84418552-40f6-fc3e-3048-4dcd949729a0
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"
cd "$TABERO_DEPLOY/Tabero"
