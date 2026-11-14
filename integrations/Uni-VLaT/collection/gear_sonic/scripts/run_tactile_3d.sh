#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${ISAAC_ROOT:?Set ISAAC_ROOT to your Isaac Sim installation}"
ROBOT_USD="${ROBOT_USD:-$ROOT/gear_sonic/data/robots/g1/g1_29dof_textured.usd}"
SOURCE_PARQUET="${1:?usage: run_tactile_3d.sh EPISODE.parquet [replay options]}"
shift

if [[ ! -f "$SOURCE_PARQUET" ]]; then
    echo "[tactile-3d] parquet not found: $SOURCE_PARQUET" >&2
    exit 2
fi
if [[ ! -x "$ISAAC_ROOT/python.sh" || ! -f "$ISAAC_ROOT/VERSION" ]]; then
    echo "[tactile-3d] invalid Isaac Sim root: $ISAAC_ROOT" >&2
    exit 2
fi

BRIDGE_DIR="${TMPDIR:-/tmp}/g1_tactile_3d"
mkdir -p "$BRIDGE_DIR"
KEY="$(printf '%s' "$SOURCE_PARQUET" | sha256sum | cut -c1-16)"
EPISODE_NPZ="$BRIDGE_DIR/episode_${KEY}.npz"
EXTRACTOR="$ROOT/gear_sonic/scripts/extract_tactile_3d_episode.py"

if [[ ! -f "$EPISODE_NPZ" || "$SOURCE_PARQUET" -nt "$EPISODE_NPZ" || "$EXTRACTOR" -nt "$EPISODE_NPZ" ]]; then
    "$ROOT/.venv_sim/bin/python" "$EXTRACTOR" \
        "$SOURCE_PARQUET" --out "$EPISODE_NPZ"
fi

# Isaac Sim 5.1 on this machine needs a task-local torch shim.  The default
# 6.0.1 installation ships a working Python runtime and must not use that shim.
ISAAC_VERSION="$(<"$ISAAC_ROOT/VERSION")"
PYTHONPATH_PREFIX="$ROOT"
if [[ "$ISAAC_VERSION" == 5.1.* ]]; then
    SHIM="$BRIDGE_DIR/runtime_shim"
    mkdir -p "$SHIM"
    ln -sfn "$ISAAC_ROOT/exts/omni.isaac.ml_archive/pip_prebundle/torch.bak" "$SHIM/torch"
    ln -sfn "$ISAAC_ROOT/exts/omni.isaac.ml_archive/pip_prebundle/torchvision.bak" "$SHIM/torchvision"
    ln -sfn "$ISAAC_ROOT/exts/omni.isaac.ml_archive/pip_prebundle/nvidia.bak" "$SHIM/nvidia"
    PYTHONPATH_PREFIX="$SHIM:$PYTHONPATH_PREFIX"
fi

echo "[tactile-3d] Isaac Sim $ISAAC_VERSION ($ISAAC_ROOT)"
export PYTHONPATH="$PYTHONPATH_PREFIX${PYTHONPATH:+:$PYTHONPATH}"
exec "$ISAAC_ROOT/python.sh" "$ROOT/gear_sonic/scripts/replay_tactile_3d.py" \
    "$EPISODE_NPZ" --robot-usd "$ROBOT_USD" "$@"
