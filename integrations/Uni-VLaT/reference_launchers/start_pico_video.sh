#!/usr/bin/env bash
set -Eeuo pipefail

# ============================================================
# PICO camera stream launcher
# Runs on the 4090 workstation.
#
# Workflow:
#   G1 camera server (:5555)
#       -> 4090 OrinVideoSender
#       -> PICO XRoboToolKit
#
# On PICO:
#   XRoboToolKit -> ZED MINI -> LISTEN
# ============================================================

: "${PICO_VIDEO_ROOT:?Set PICO_VIDEO_ROOT to XRoboToolkit-Orin-Video-Sender}"
ROOT="$PICO_VIDEO_ROOT"

G1_IP="${G1_IP:-192.168.123.164}"
G1_CAMERA_PORT="${G1_CAMERA_PORT:-5555}"
G1_TACTILE_PORT="${G1_TACTILE_PORT:-5558}"
CONTROL_PORT="${CONTROL_PORT:-13579}"
CAM_NAME="${CAM_NAME:-ego_view_left}"
TACTILE_STALE_MS="${TACTILE_STALE_MS:-150}"

# Optional:
#   PREVIEW=1 ./start_pico_video.sh
#   DUMP_H264=1 ./start_pico_video.sh
PREVIEW="${PREVIEW:-0}"
DUMP_H264="${DUMP_H264:-0}"

echo "============================================================"
echo " PICO Camera Stream Launcher"
echo "============================================================"

# ---------- Basic checks ----------
if [[ ! -d "$ROOT" ]]; then
    echo "[ERROR] Project not found:"
    echo "        $ROOT"
    exit 1
fi

cd "$ROOT"

if [[ ! -x "./OrinVideoSender" ]]; then
    echo "[INFO] OrinVideoSender not found. Building..."
    make
fi

if [[ ! -x "./OrinVideoSender" ]]; then
    echo "[ERROR] Failed to build OrinVideoSender."
    exit 1
fi

# ---------- Detect workstation Wi-Fi IP ----------
WIFI_IP=""

# Prefer the known Wi-Fi interface.
if ip -4 -br addr show wlo1 >/dev/null 2>&1; then
    WIFI_IP="$(ip -4 -br addr show wlo1 | awk '{print $3}' | cut -d/ -f1 | head -n1)"
fi

# Fallback: find an address on the 192.168.3.x LAN.
if [[ -z "$WIFI_IP" ]]; then
    WIFI_IP="$(ip -4 -br addr | awk '$3 ~ /^192\.168\.3\./ {print $3}' | cut -d/ -f1 | head -n1)"
fi

if [[ -z "$WIFI_IP" ]]; then
    echo "[ERROR] Could not detect workstation Wi-Fi IP on 192.168.3.x."
    echo "Current IPv4 interfaces:"
    ip -4 -br addr
    exit 1
fi

# ---------- Check G1 camera source ----------
if ! ping -c 1 -W 1 "$G1_IP" >/dev/null 2>&1; then
    echo "[ERROR] Cannot reach G1 at $G1_IP."
    echo "Check the Ethernet cable / G1 network."
    exit 1
fi

if command -v nc >/dev/null 2>&1; then
    if ! nc -z -w 1 "$G1_IP" "$G1_CAMERA_PORT" >/dev/null 2>&1; then
        echo "[ERROR] G1 camera server is not reachable at:"
        echo "        $G1_IP:$G1_CAMERA_PORT"
        echo
        echo "Start this on the G1 first:"
        echo "  cd ~/GR00T-WholeBodyControl"
        echo "  ./start_g1_services.sh"
        exit 1
    fi
    if ! nc -z -w 1 "$G1_IP" "$G1_TACTILE_PORT" >/dev/null 2>&1; then
        echo "[WARN] G1 tactile service is not reachable at:"
        echo "       $G1_IP:$G1_TACTILE_PORT"
        echo "       PICO will show TACTILE SIGNAL LOST after startup."
    fi
fi

# ---------- Check GStreamer encoder ----------
if ! gst-inspect-1.0 x264enc >/dev/null 2>&1; then
    echo "[ERROR] GStreamer x264enc is missing."
    echo "Install the GStreamer plugins used by OrinVideoSender first."
    exit 1
fi

echo "[OK] Workstation Wi-Fi IP : $WIFI_IP"
echo "[OK] G1 camera source      : tcp://$G1_IP:$G1_CAMERA_PORT"
echo "[OK] G1 tactile alarm      : tcp://$G1_IP:$G1_TACTILE_PORT"
echo "[OK] Camera stream         : $CAM_NAME"
echo "[OK] PICO control endpoint : $WIFI_IP:$CONTROL_PORT"
echo

echo "On PICO:"
echo "  XRoboToolKit -> ZED MINI -> LISTEN"
echo
echo "Keep this terminal running while using the PICO camera view."
echo "Press Ctrl+C here to stop the video sender."
echo "============================================================"
echo

ARGS=(
    --listen "$WIFI_IP:$CONTROL_PORT"
    --zmq-source "tcp://$G1_IP:$G1_CAMERA_PORT"
    --cam-name "$CAM_NAME"
    --tactile-source "tcp://$G1_IP:$G1_TACTILE_PORT"
    --tactile-stale-ms "$TACTILE_STALE_MS"
)

if [[ "$PREVIEW" == "1" ]]; then
    ARGS+=(--preview)
fi

if [[ "$DUMP_H264" == "1" ]]; then
    ARGS+=(--dump-h264 /tmp/pico_sender.h264)
fi

exec ./OrinVideoSender "${ARGS[@]}"
