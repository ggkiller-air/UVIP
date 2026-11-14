#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
INTEGRITY_SCRIPT="${SOURCE_INTEGRITY_SCRIPT:-${REPO_ROOT}/gear_sonic/tactile_3d/source_integrity.py}"
PREPARE_SCRIPT="${PREPARE_SCRIPT:-${SCRIPT_DIR}/prepare_merged_clean_catalog.py}"
REPLAY_SCRIPT="${REPLAY_SCRIPT:-${SCRIPT_DIR}/replay_tactile_3d.py}"
OPENCV_VIEWER_SCRIPT="${OPENCV_VIEWER_SCRIPT:-${SCRIPT_DIR}/tactile_3d_opencv_viewer.py}"
: "${ISAAC_SIM_ROOT:?Set ISAAC_SIM_ROOT to your Isaac Sim 6.0.1 installation}"
ROBOT_USD="${ROBOT_USD:-${REPO_ROOT}/gear_sonic/data/robots/g1/g1_29dof_textured.usd}"
BWRAP_BIN="${BWRAP_BIN:-bwrap}"

DEFAULT_CACHE_BASE="${XDG_CACHE_HOME:-${HOME:?HOME is not set}/.cache}"
CACHE_ROOT="${DEFAULT_CACHE_BASE}/gear_sonic/merged_clean_3d"
PREPARE_ONLY=0
NATIVE_WINDOW=0
EXTERNAL_VIEW=1
VIEWER_CANCEL_BEFORE_READY=75
UI_PID=""
ISAAC_PID=""
declare -a DATASET_ROOTS=()
declare -a VIEWER_ARGS=()

usage() {
    cat <<'EOF'
Usage: run_merged_clean_3d.sh [launcher options] [-- viewer options]

Launcher options:
  --dataset-root PATH  Add a dataset or a parent to search recursively for
                       *merged_clean datasets (repeatable). Defaults to a
                       recursive search below outputs/.
  --cache-root PATH    Writable external cache directory.
  --prepare-only       Validate protection and build the catalog, then exit.
  --native-window      Use the native Kit window instead of the stable
                       offscreen + OpenCV viewer.
  -h, --help           Show this help. Pass viewer --help after a bare --.

All unrecognised arguments are forwarded to replay_tactile_3d.py.
EOF
}

while (($#)); do
    case "$1" in
        --dataset-root)
            (($# >= 2)) || { echo "[merged-clean] --dataset-root needs a path" >&2; exit 2; }
            DATASET_ROOTS+=("$2")
            shift 2
            ;;
        --dataset-root=*)
            DATASET_ROOTS+=("${1#*=}")
            shift
            ;;
        --cache-root)
            (($# >= 2)) || { echo "[merged-clean] --cache-root needs a path" >&2; exit 2; }
            CACHE_ROOT="$2"
            shift 2
            ;;
        --cache-root=*)
            CACHE_ROOT="${1#*=}"
            shift
            ;;
        --prepare-only)
            PREPARE_ONLY=1
            shift
            ;;
        --native-window)
            NATIVE_WINDOW=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            VIEWER_ARGS+=("$@")
            break
            ;;
        *)
            VIEWER_ARGS+=("$1")
            shift
            ;;
    esac
done

if ((NATIVE_WINDOW)); then
    EXTERNAL_VIEW=0
fi
for argument in "${VIEWER_ARGS[@]}"; do
    case "$argument" in
        --headless|--catalog-smoke|--render-frame|--render-frame=*)
            EXTERNAL_VIEW=0
            ;;
        --external-view-dir|--external-view-dir=*)
            echo "[merged-clean] --external-view-dir is managed by the launcher" >&2
            exit 2
            ;;
    esac
done

if ((${#DATASET_ROOTS[@]} == 0)); then
    if [[ ! -d "${REPO_ROOT}/outputs" ]]; then
        echo "[merged-clean] outputs directory not found: ${REPO_ROOT}/outputs" >&2
        exit 2
    fi
    mapfile -d '' -t DATASET_ROOTS < <(
        find "${REPO_ROOT}/outputs" -mindepth 1 \
            -type d -name '*merged_clean' -print0 -prune | sort -z
    )
else
    declare -a REQUESTED_ROOTS=("${DATASET_ROOTS[@]}")
    DATASET_ROOTS=()
    for requested in "${REQUESTED_ROOTS[@]}"; do
        if [[ -L "$requested" ]]; then
            echo "[merged-clean] dataset root must not be a symlink: $requested" >&2
            exit 2
        fi
        if [[ ! -d "$requested" ]]; then
            echo "[merged-clean] dataset root is not a directory: $requested" >&2
            exit 2
        fi
        if [[ "$(basename -- "$requested")" == *merged_clean ]]; then
            DATASET_ROOTS+=("$requested")
            continue
        fi

        declare -a discovered=()
        mapfile -d '' -t discovered < <(
            find "$requested" -mindepth 1 \
                -type d -name '*merged_clean' -print0 -prune | sort -z
        )
        if ((${#discovered[@]} == 0)); then
            echo "[merged-clean] no *merged_clean datasets under: $requested" >&2
            exit 2
        fi
        DATASET_ROOTS+=("${discovered[@]}")
    done
fi
if ((${#DATASET_ROOTS[@]} == 0)); then
    echo "[merged-clean] no *merged_clean dataset directories found" >&2
    exit 2
fi

declare -a CANONICAL_ROOTS=()
declare -A SEEN_ROOTS=()
for root in "${DATASET_ROOTS[@]}"; do
    if [[ -L "$root" ]]; then
        echo "[merged-clean] dataset root must not be a symlink: $root" >&2
        exit 2
    fi
    if [[ ! -d "$root" ]]; then
        echo "[merged-clean] dataset root is not a directory: $root" >&2
        exit 2
    fi
    canonical="$(readlink -f -- "$root")"
    if [[ -z "${SEEN_ROOTS[$canonical]+present}" ]]; then
        CANONICAL_ROOTS+=("$canonical")
        SEEN_ROOTS[$canonical]=1
    fi
done
mapfile -t DATASET_ROOTS < <(printf '%s\n' "${CANONICAL_ROOTS[@]}" | sort)

# Resolve the intended location before creating anything. A bad cache path
# inside a source dataset must fail without leaving even an empty directory.
CACHE_ROOT="$(realpath -m -- "$CACHE_ROOT")"
for root in "${DATASET_ROOTS[@]}"; do
    if [[ "$CACHE_ROOT" == "$root" || "$CACHE_ROOT" == "$root/"* ]]; then
        echo "[merged-clean] cache must be outside dataset roots: $CACHE_ROOT" >&2
        exit 2
    fi
done
mkdir -p -- "$CACHE_ROOT"
CACHE_ROOT="$(readlink -f -- "$CACHE_ROOT")"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    HOST_PYTHON="$PYTHON_BIN"
elif [[ -x "${REPO_ROOT}/.venv_sim/bin/python" ]]; then
    HOST_PYTHON="${REPO_ROOT}/.venv_sim/bin/python"
else
    HOST_PYTHON="$(command -v python3)"
fi
if [[ ! -x "$HOST_PYTHON" ]]; then
    echo "[merged-clean] Python is not executable: $HOST_PYTHON" >&2
    exit 1
fi
if ! BWRAP_PATH="$(command -v -- "$BWRAP_BIN")"; then
    echo "[merged-clean] bubblewrap not found: $BWRAP_BIN" >&2
    exit 1
fi
for required in "$INTEGRITY_SCRIPT" "$PREPARE_SCRIPT"; do
    if [[ ! -f "$required" ]]; then
        echo "[merged-clean] required script not found: $required" >&2
        exit 1
    fi
done

mkdir -p -- "$CACHE_ROOT/sessions" "$CACHE_ROOT/tmp" "$CACHE_ROOT/pycache"
SESSION_DIR="$(mktemp -d -- "$CACHE_ROOT/sessions/session.XXXXXXXX")"
SOURCE_SNAPSHOT="$SESSION_DIR/source_before.json"
CATALOG_OUT="$SESSION_DIR/catalog.json"

declare -a ROOT_OPTIONS=()
declare -a BWRAP_OPTIONS=(
    --die-with-parent
    --unshare-net
    --bind / /
    --dev-bind /dev /dev
    --chdir "$REPO_ROOT"
)
for root in "${DATASET_ROOTS[@]}"; do
    ROOT_OPTIONS+=(--root "$root")
    BWRAP_OPTIONS+=(--ro-bind "$root" "$root")
done

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="$CACHE_ROOT/pycache"
export TMPDIR="$CACHE_ROOT/tmp"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

"$HOST_PYTHON" "$INTEGRITY_SCRIPT" snapshot \
    "${ROOT_OPTIONS[@]}" --output "$SOURCE_SNAPSHOT"

terminate_child() {
    local pid="$1"
    [[ -n "$pid" ]] || return 0
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        for _ in {1..20}; do
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.05
        done
        if kill -0 "$pid" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
    fi
    wait "$pid" 2>/dev/null || true
}

verify_on_exit() {
    local original_status=$?
    local verify_status=0
    trap - EXIT INT TERM
    terminate_child "$ISAAC_PID"
    terminate_child "$UI_PID"
    if "$HOST_PYTHON" "$INTEGRITY_SCRIPT" verify \
        --snapshot "$SOURCE_SNAPSHOT" "${ROOT_OPTIONS[@]}"; then
        verify_status=0
    else
        verify_status=$?
        echo "[merged-clean] FATAL: source integrity verification failed" >&2
    fi
    if ((verify_status != 0)); then
        exit 90
    fi
    exit "$original_status"
}
trap verify_on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# This is a non-mutating active write probe: it opens an existing file with
# O_WRONLY but writes no bytes.  The nested read-only bind must return EROFS.
"$BWRAP_PATH" "${BWRAP_OPTIONS[@]}" \
    "$HOST_PYTHON" "$INTEGRITY_SCRIPT" probe-read-only "${ROOT_OPTIONS[@]}"

declare -a PREPARE_OPTIONS=(
    --cache-root "$CACHE_ROOT"
    --catalog-out "$CATALOG_OUT"
)
for root in "${DATASET_ROOTS[@]}"; do
    PREPARE_OPTIONS+=(--dataset-root "$root")
done
"$BWRAP_PATH" "${BWRAP_OPTIONS[@]}" \
    "$HOST_PYTHON" "$PREPARE_SCRIPT" "${PREPARE_OPTIONS[@]}"

if [[ ! -s "$CATALOG_OUT" ]]; then
    echo "[merged-clean] prepare did not create a catalog: $CATALOG_OUT" >&2
    exit 1
fi
echo "[merged-clean] catalog ready: $CATALOG_OUT" >&2

if ((PREPARE_ONLY)); then
    exit 0
fi

if [[ ! -x "$ISAAC_SIM_ROOT/python.sh" ]]; then
    echo "[merged-clean] Isaac Sim 6.0.1 Python not found: $ISAAC_SIM_ROOT/python.sh" >&2
    exit 1
fi
if [[ ! -f "$ISAAC_SIM_ROOT/VERSION" ]] || \
   [[ "$(<"$ISAAC_SIM_ROOT/VERSION")" != 6.0.1-* ]]; then
    echo "[merged-clean] expected Isaac Sim 6.0.1 at: $ISAAC_SIM_ROOT" >&2
    exit 1
fi
if [[ ! -f "$REPLAY_SCRIPT" ]]; then
    echo "[merged-clean] replay script not found: $REPLAY_SCRIPT" >&2
    exit 1
fi
if ((EXTERNAL_VIEW)) && [[ ! -f "$OPENCV_VIEWER_SCRIPT" ]]; then
    echo "[merged-clean] OpenCV viewer not found: $OPENCV_VIEWER_SCRIPT" >&2
    exit 1
fi

declare -a REPLAY_OPTIONS=(--catalog "$CATALOG_OUT")
viewer_supplies_robot=0
viewer_supplies_shot=0
for argument in "${VIEWER_ARGS[@]}"; do
    case "$argument" in
        --robot-usd|--robot-usd=*) viewer_supplies_robot=1 ;;
        --shot|--shot=*) viewer_supplies_shot=1 ;;
    esac
done
if ((viewer_supplies_robot == 0)); then
    if [[ ! -f "$ROBOT_USD" ]]; then
        echo "[merged-clean] default robot USD not found: $ROBOT_USD" >&2
        exit 1
    fi
    REPLAY_OPTIONS+=(--robot-usd "$ROBOT_USD")
fi
((viewer_supplies_shot)) || REPLAY_OPTIONS+=(--shot full)

if ((EXTERNAL_VIEW)); then
    viewer_supplies_width=0
    viewer_supplies_height=0
    for argument in "${VIEWER_ARGS[@]}"; do
        case "$argument" in
            --width|--width=*) viewer_supplies_width=1 ;;
            --height|--height=*) viewer_supplies_height=1 ;;
        esac
    done
    # 960x720 keeps the full robot visible while preserving enough pixels for
    # the fabric normal/AO maps to survive display downsampling.
    ((viewer_supplies_width)) || REPLAY_OPTIONS+=(--width 960)
    ((viewer_supplies_height)) || REPLAY_OPTIONS+=(--height 720)

    EXTERNAL_VIEW_DIR="$SESSION_DIR/external_view"
    mkdir -p -- "$EXTERNAL_VIEW_DIR"
    FRAME_FILE="$EXTERNAL_VIEW_DIR/frames.mmap"
    COMMAND_SOCKET="$EXTERNAL_VIEW_DIR/commands.sock"
    REPLAY_OPTIONS+=(--external-view-dir "$EXTERNAL_VIEW_DIR")

    "$HOST_PYTHON" "$OPENCV_VIEWER_SCRIPT" \
        --frame-file "$FRAME_FILE" \
        --command-socket "$COMMAND_SOCKET" &
    UI_PID=$!
    sleep 0.2
    if ! kill -0 "$UI_PID" 2>/dev/null; then
        set +e
        wait "$UI_PID"
        ui_status=$?
        set -e
        UI_PID=""
        echo "[merged-clean] OpenCV viewer failed during startup" >&2
        ((ui_status != 0)) || ui_status=1
        exit "$ui_status"
    fi

    "$BWRAP_PATH" "${BWRAP_OPTIONS[@]}" \
        "$ISAAC_SIM_ROOT/python.sh" "$REPLAY_SCRIPT" \
        "${REPLAY_OPTIONS[@]}" "${VIEWER_ARGS[@]}" &
    ISAAC_PID=$!

    set +e
    finished_pid=""
    wait -n -p finished_pid "$ISAAC_PID" "$UI_PID"
    first_status=$?
    set -e
    if [[ "$finished_pid" == "$UI_PID" ]]; then
        UI_PID=""
        if ((first_status == VIEWER_CANCEL_BEFORE_READY)); then
            terminate_child "$ISAAC_PID"
            ISAAC_PID=""
            echo "[merged-clean] startup cancelled before the renderer connected" >&2
            exit 0
        fi
        # The viewer sends quit before closing. Give the Isaac loop time to
        # consume it and shut down cleanly; a crashed viewer must not leave a
        # hidden renderer running forever.
        for _ in {1..100}; do
            kill -0 "$ISAAC_PID" 2>/dev/null || break
            sleep 0.05
        done
        if kill -0 "$ISAAC_PID" 2>/dev/null; then
            terminate_child "$ISAAC_PID"
            ISAAC_PID=""
            if ((first_status == 0)); then
                echo "[merged-clean] viewer closed but Isaac did not stop cleanly" >&2
                exit 1
            fi
            exit "$first_status"
        fi
        set +e
        wait "$ISAAC_PID"
        isaac_status=$?
        set -e
        ISAAC_PID=""
        ((first_status == 0)) || exit "$first_status"
        exit "$isaac_status"
    fi

    ISAAC_PID=""
    terminate_child "$UI_PID"
    UI_PID=""
    exit "$first_status"
fi

"$BWRAP_PATH" "${BWRAP_OPTIONS[@]}" \
    "$ISAAC_SIM_ROOT/python.sh" "$REPLAY_SCRIPT" \
    "${REPLAY_OPTIONS[@]}" "${VIEWER_ARGS[@]}"
