#!/usr/bin/env bash
export TABERO_DEPLOY="${TABERO_DEPLOY:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
export TABERO_RUNTIME="${TABERO_RUNTIME:-/data/wangzihao/tabero_rtx}"
export TABERO_MODEL_ENV="${TABERO_MODEL_ENV:-$TABERO_DEPLOY/Tabero-VTLA/.venv}"
if [[ ! -f "$TABERO_MODEL_ENV/bin/activate" ]]; then
    echo "Tabero policy environment missing: $TABERO_MODEL_ENV; set TABERO_MODEL_ENV to an existing environment." >&2
    return 1
fi
source "$TABERO_MODEL_ENV/bin/activate"
export LD_LIBRARY_PATH="$TABERO_RUNTIME/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$TABERO_RUNTIME/cache"
export HF_HOME="$TABERO_RUNTIME/cache/huggingface"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export OPENPI_DATA_HOME="$TABERO_RUNTIME/cache/openpi"
export UV_CACHE_DIR="$TABERO_RUNTIME/cache/uv"
export TMPDIR="$TABERO_RUNTIME/tmp"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Keep the device visibility assigned by Slurm or the caller.
export PYTHONPATH="$TABERO_DEPLOY/Tabero-VTLA/src:$TABERO_DEPLOY/Tabero-VTLA/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$TABERO_DEPLOY/Tabero-VTLA"
