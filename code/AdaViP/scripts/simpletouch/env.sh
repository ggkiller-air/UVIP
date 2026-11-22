#!/usr/bin/env bash
# Isolated import overlay; never changes the existing FTP-1 environment.
set -euo pipefail
simpletouch_code="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export SIMPLETOUCH_NATIVE="${SIMPLETOUCH_NATIVE:-$simpletouch_code/third_party/simpletouch_native}"
export SIMPLETOUCH_PYTHON="${SIMPLETOUCH_PYTHON:-/public/home/wangzihao/.venvs/uvip-ftp1/bin/python}"
export PYTHONPATH="$simpletouch_code:$SIMPLETOUCH_NATIVE:$SIMPLETOUCH_NATIVE/packages/openpi-client/src:/public/home/wangzihao/.venvs/uvip-simpletouch-extra:/public/home/wangzihao/.venvs/uvip-advanced-extra${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
