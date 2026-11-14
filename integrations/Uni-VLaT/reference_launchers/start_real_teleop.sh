#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${UNIVLAT_COLLECTION_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../collection" && pwd)}"
DEPLOY_DIR="$ROOT/gear_sonic_deploy"
TELEOP_ACTIVATE="$ROOT/.venv_teleop/bin/activate"

echo "======================================"
echo " SONIC Real Robot Teleop Launcher"
echo "======================================"

# 1) Basic path checks
if [[ ! -d "$ROOT" ]]; then
    echo "[ERROR] Repo not found: $ROOT"
    exit 1
fi

if [[ ! -f "$DEPLOY_DIR/scripts/setup_env.sh" ]]; then
    echo "[ERROR] Missing deploy environment:"
    echo "        $DEPLOY_DIR/scripts/setup_env.sh"
    exit 1
fi

if [[ ! -f "$TELEOP_ACTIVATE" ]]; then
    echo "[ERROR] Missing teleop environment:"
    echo "        $TELEOP_ACTIVATE"
    exit 1
fi

# 2) Do not allow sim + real at the same time
if pgrep -af "run_sim_loop.py" >/dev/null 2>&1; then
    echo
    echo "[ERROR] MuJoCo simulation is still running:"
    pgrep -af "run_sim_loop.py" || true
    echo
    echo "Stop the simulation first, then run this script again."
    exit 1
fi

echo "[OK] No run_sim_loop.py process detected."

# 3) Check Unitree wired control network
CONTROL_LINE="$(ip -4 -br addr | grep '192\.168\.123\.' || true)"
if [[ -z "$CONTROL_LINE" ]]; then
    echo
    echo "[ERROR] No 192.168.123.x interface detected."
    echo "Connect the Ethernet cable between the 4090 workstation and G1,"
    echo "then configure/verify the Unitree control network."
    echo
    echo "Current IPv4 interfaces:"
    ip -4 -br addr
    exit 1
fi

echo "[OK] Unitree control network detected:"
echo "$CONTROL_LINE"

# 4) Need a terminal emulator to keep deploy and PICO in separate windows
if ! command -v gnome-terminal >/dev/null 2>&1; then
    echo
    echo "[ERROR] gnome-terminal not found."
    exit 1
fi

echo
echo "======================================"
echo " SAFETY CHECK"
echo "======================================"
echo "Robot area must be clear."
echo "Emergency stop:"
echo "  - PICO: A+B+X+Y"
echo "  - SONIC deploy terminal: press O"
echo
echo "This script only starts the software processes."
echo "It does NOT press the PICO engage/calibration buttons for you."
echo

read -r -p "Type YES to launch real-robot teleop processes: " ANSWER
if [[ "$ANSWER" != "YES" ]]; then
    echo "Cancelled."
    exit 0
fi

echo
echo "[INFO] Launching SONIC real deploy..."

gnome-terminal \
    --title="SONIC REAL DEPLOY - O = EMERGENCY STOP" \
    -- bash -lc "
        cd '$DEPLOY_DIR'
        source scripts/setup_env.sh
        echo
        echo '===== SONIC REAL DEPLOY ====='
        echo 'Emergency stop: press O in this terminal'
        echo
        ./deploy.sh --input-type zmq_manager real
        echo
        echo 'SONIC deploy process exited.'
        exec bash
    "

sleep 2

echo "[INFO] Launching PICO teleop streamer..."

gnome-terminal \
    --title="PICO TELEOP STREAMER" \
    -- bash -lc "
        cd '$ROOT'
        source '$TELEOP_ACTIVATE'
        echo
        echo '===== PICO TELEOP STREAMER ====='
        echo
        python gear_sonic/scripts/pico_manager_thread_server.py --manager
        echo
        echo 'PICO streamer process exited.'
        exec bash
    "

echo
echo "======================================"
echo " [OK] Processes launched"
echo "======================================"
echo "1) Wait for SONIC deploy to show: Init done"
echo "2) Confirm PICO streamer is connected"
echo "3) Stand in the correct calibration pose"
echo "4) Only then use the PICO buttons to engage/calibrate"
echo
