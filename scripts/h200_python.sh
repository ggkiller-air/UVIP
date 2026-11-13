#!/usr/bin/env bash
# Use the existing H200 environments without changing shared editable installs.
# Usage: bash scripts/h200_python.sh manifeel -m scripts.manifeel.train_stage2_l1_s0 --help
set -euo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
benchmark="${1:?Usage: h200_python.sh manifeel|univtac|tabero|openvitac|ftp1|tabero-vtla [python arguments]}"
shift
export PYTHONDONTWRITEBYTECODE=1
case "$benchmark" in
    manifeel|tabero)
        cd "$workspace/code/AdaViP"
        source scripts/manifeel/common.sh
        activate_manifeel
        python_bin="$MANIFEEL_PYTHON"
        ;;
    univtac)
        cd "$workspace/benchmarks/UniVTAC/repo"
        # Match l1_six_task_train.sbatch; the legacy UniVTAC Conda environment
        # is for a different policy stack and does not contain diffusers.
        python_bin="${UNIVTAC_DP_PYTHON:-/public/home/wangzihao/.local/miniforge3/envs/manifeel/bin/python}"
        export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
        ;;
    openvitac)
        cd "$workspace/code/AdaViP"
        source scripts/openvitac/common.sh
        python_bin="$OPENVITAC_PYTHON"
        ;;
    ftp1|tabero-vtla)
        cd "$workspace/code/AdaViP"
        native_kind="${benchmark%-vtla}"
        native_source="${UVIP_NATIVE_SOURCE:-$PWD/third_party/${native_kind}_native}"
        [[ -d "$native_source/src" ]] || { echo "Native source missing: $native_source" >&2; exit 1; }
        python_bin="${UVIP_NATIVE_PYTHON:-/public/home/wangzihao/.venvs/uvip-ftp1/bin/python}"
        export PYTHONPATH="$PWD:$native_source/src:$native_source/packages/openpi-client/src:/public/home/wangzihao/.venvs/uvip-advanced-extra${PYTHONPATH:+:$PYTHONPATH}"
        ;;
    *) echo "Unknown H200 environment: $benchmark" >&2; exit 2 ;;
esac
[[ -x "$python_bin" ]] || { echo "Existing Python missing: $python_bin" >&2; exit 1; }
exec "$python_bin" "$@"
