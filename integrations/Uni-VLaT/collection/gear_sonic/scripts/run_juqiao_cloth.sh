#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
: "${ISAAC_SIM_ROOT:?Set ISAAC_SIM_ROOT to your Isaac Sim 6.0.1 installation}"

if [[ ! -x "${ISAAC_SIM_ROOT}/python.sh" ]]; then
    echo "[ERROR] Isaac Sim Python not found: ${ISAAC_SIM_ROOT}/python.sh" >&2
    exit 1
fi
if [[ ! -f "${ISAAC_SIM_ROOT}/VERSION" ]] || \
   [[ "$(<"${ISAAC_SIM_ROOT}/VERSION")" != 6.0.1-* ]]; then
    echo "[ERROR] JuQiao cloth demo requires Isaac Sim 6.0.1: ${ISAAC_SIM_ROOT}" >&2
    exit 1
fi

STATUS_FILE="$(mktemp /tmp/juqiao-cloth-status.XXXXXX)"
trap 'rm -f -- "${STATUS_FILE}"' EXIT

set +e
env -u CONDA_PREFIX -u VIRTUAL_ENV \
    PYTHONPATH="${REPO_ROOT}" \
    JUQIAO_STATUS_FILE="${STATUS_FILE}" \
    "${ISAAC_SIM_ROOT}/python.sh" \
    "${SCRIPT_DIR}/demo_juqiao_cloth.py" "$@"
PYTHON_STATUS=$?
set -e

if (( PYTHON_STATUS != 0 )); then
    exit "${PYTHON_STATUS}"
fi
if [[ -s "${STATUS_FILE}" ]]; then
    read -r RESULT_STATUS < "${STATUS_FILE}"
    if [[ "${RESULT_STATUS}" =~ ^[0-9]+$ ]]; then
        exit "${RESULT_STATUS}"
    fi
fi
exit "${PYTHON_STATUS}"
