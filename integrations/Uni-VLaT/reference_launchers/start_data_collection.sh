#!/usr/bin/env bash
set -Eeuo pipefail

: "${TASK_PROMPT:?Set TASK_PROMPT to the instruction for this recording}"
ROOT="${UNIVLAT_COLLECTION_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../collection" && pwd)}"
G1_IP="${G1_IP:-192.168.123.164}"
CAMERA_PORT="${CAMERA_PORT:-5555}"
TACTILE_PORT="${TACTILE_PORT:-5558}"

echo "============================================================"
echo " SONIC Real-Robot Data Collection Launcher"
echo "============================================================"
echo " Task prompt : $TASK_PROMPT"
echo " G1 IP       : $G1_IP"
echo "============================================================"
echo

if [[ ! -d "$ROOT" ]]; then
    echo "[ERROR] Repo not found: $ROOT"
    exit 1
fi

cd "$ROOT"

if [[ ! -x ".venv_data_collection/bin/python" ]]; then
    echo "[ERROR] .venv_data_collection is missing."
    exit 1
fi

if [[ ! -f ".venv_teleop/bin/activate" ]]; then
    echo "[ERROR] .venv_teleop is missing."
    exit 1
fi

if ! command -v tmux >/dev/null 2>&1; then
    echo "[ERROR] tmux is not installed."
    echo "Run: sudo apt install -y tmux"
    exit 1
fi

if pgrep -af "run_sim_loop.py" >/dev/null 2>&1; then
    echo "[ERROR] MuJoCo simulation is still running:"
    pgrep -af "run_sim_loop.py" || true
    exit 1
fi

if tmux has-session -t sonic_data_collection 2>/dev/null; then
    echo "[ERROR] tmux session 'sonic_data_collection' already exists."
    echo "Use: tmux attach -t sonic_data_collection"
    exit 1
fi

if pgrep -af "pico_manager_thread_server.py|run_data_exporter.py" >/dev/null 2>&1; then
    echo "[ERROR] Existing teleop/data-collection process detected:"
    pgrep -af "pico_manager_thread_server.py|run_data_exporter.py" || true
    echo "Stop the previous stack first."
    exit 1
fi

if ! ip -4 -br addr | grep -q '192\.168\.123\.'; then
    echo "[ERROR] No 192.168.123.x interface detected."
    exit 1
fi

if ! ping -c 1 -W 1 "$G1_IP" >/dev/null 2>&1; then
    echo "[ERROR] Cannot reach G1 at $G1_IP."
    exit 1
fi

echo "[OK] G1 control network reachable."

python3 - "$G1_IP" "$CAMERA_PORT" "$TACTILE_PORT" <<'PY'
import socket, sys
host = sys.argv[1]
pairs = [(int(sys.argv[2]), "camera"), (int(sys.argv[3]), "tactile")]
failed = False
for port, name in pairs:
    s = socket.socket()
    s.settimeout(1.0)
    try:
        s.connect((host, port))
        print(f"[OK] G1 {name} service reachable: {host}:{port}")
    except Exception as e:
        print(f"[ERROR] G1 {name} service not reachable: {host}:{port} ({e})")
        failed = True
    finally:
        s.close()
if failed:
    print("Start ./start_g1_services.sh on G1 first.")
    sys.exit(1)
PY

echo
echo "SAFETY:"
echo "  PICO emergency stop: A+B+X+Y"
echo "  C++ deploy pane: press O"
echo
echo "This will start deploy + PICO + data exporter + camera viewer."
echo "It will NOT press the PICO engage/calibration buttons for you."
echo

read -r -p "Type YES to start real data collection: " ANSWER
if [[ "$ANSWER" != "YES" ]]; then
    echo "Cancelled."
    exit 0
fi

exec .venv_data_collection/bin/python \
    gear_sonic/scripts/launch_data_collection.py \
    --camera-host "$G1_IP" \
    --camera-port "$CAMERA_PORT" \
    --task-prompt "$TASK_PROMPT" \
    --stereo-ego-view \
    --record-tactile \
    --tactile-mode triple \
    --tactile-zmq-host "$G1_IP" \
    --tactile-zmq-port "$TACTILE_PORT"
