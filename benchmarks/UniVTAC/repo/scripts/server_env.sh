#!/usr/bin/env bash

UNIVTAC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export UNIVTAC_ROOT
source "$UNIVTAC_ROOT/.venv/bin/activate"
export HF_HOME="$UNIVTAC_ROOT/.runtime/cache/huggingface"
export HF_HUB_DISABLE_XET=1
export UV_CACHE_DIR="$UNIVTAC_ROOT/.runtime/cache/uv"
export PIP_NO_CACHE_DIR=1
export TMPDIR="$UNIVTAC_ROOT/.runtime/tmp"
export TORCH_HOME="$UNIVTAC_ROOT/.runtime/cache/torch"
export XDG_CACHE_HOME="$UNIVTAC_ROOT/.runtime/cache"
export CUDA_HOME="$UNIVTAC_ROOT/.runtime/cuda"
export PATH="$UNIVTAC_ROOT/.runtime/bin:$CUDA_HOME/bin:$UNIVTAC_ROOT/.runtime/sysroot/usr/bin:$PATH"
export LD_LIBRARY_PATH="$UNIVTAC_ROOT/.runtime/nvidia-libs:$UNIVTAC_ROOT/.runtime/sysroot/usr/lib/x86_64-linux-gnu:$CUDA_HOME/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CMAKE_TOOLCHAIN_FILE="$UNIVTAC_ROOT/.runtime/vcpkg/scripts/buildsystems/vcpkg.cmake"
export CMAKE_PREFIX_PATH="$UNIVTAC_ROOT/.runtime/sysroot/usr${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export CPATH="$UNIVTAC_ROOT/.runtime/sysroot/usr/include${CPATH:+:$CPATH}"
export VCPKG_OVERLAY_PORTS="$UNIVTAC_ROOT/scripts/vcpkg-overlay"
export CMAKE_CUDA_ARCHITECTURES=86
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OMNI_KIT_ACCEPT_EULA=YES
export VK_ICD_FILENAMES="$UNIVTAC_ROOT/.runtime/nvidia_icd.json"
export PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR" "$HF_HOME" "$TORCH_HOME" "$UNIVTAC_ROOT/.runtime/bin"
if [[ ! -x "$UNIVTAC_ROOT/.runtime/bin/ffmpeg" ]]; then
    ffmpeg_binary="$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
    ln -sfn "$ffmpeg_binary" "$UNIVTAC_ROOT/.runtime/bin/ffmpeg"
    unset ffmpeg_binary
fi
