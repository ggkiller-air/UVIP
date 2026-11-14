#!/usr/bin/env bash
set -Eeuo pipefail

# Run this script on the G1 onboard computer.  It prepares only the camera and
# tactile data services shared by teleoperation, data collection, and policy
# deployment.  It never starts the motor-control stack.

ROOT="${G1_WBC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../collection" && pwd)}"
CAMERA_SERVICE="${CAMERA_SERVICE:-composed_camera_server.service}"
CAMERA_PORT="${CAMERA_PORT:-5555}"
TACTILE_PORT="${TACTILE_PORT:-5558}"
TACTILE_PORTS="${TACTILE_PORTS:-}"
TACTILE_PYTHON="${TACTILE_PYTHON:-python3}"
SESSION_NAME="${G1_SERVICES_SESSION:-sonic_g1_services}"

info() { printf '[OK] %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*" >&2; }
die() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<EOF
SONIC G1 camera/tactile service helper

Usage:
  $(basename "$0") start [--attach]
  $(basename "$0") status
  $(basename "$0") attach
  $(basename "$0") stop

Optional environment variables:
  TACTILE_PORTS=/dev/ttyACM0,/dev/ttyACM1,/dev/ttyACM2
  TACTILE_PYTHON=python3
  CAMERA_SERVICE=composed_camera_server.service

This script does not start or enable robot motion control.
EOF
}

session_exists() {
    tmux has-session -t "${SESSION_NAME}" 2>/dev/null
}

port_listening() {
    local port="$1"
    ss -ltnH "( sport = :${port} )" 2>/dev/null | grep -q .
}

detect_tactile_ports() {
    local -a detected=()
    local path
    if [[ -n "${TACTILE_PORTS}" ]]; then
        IFS=',' read -r -a detected <<< "${TACTILE_PORTS}"
    else
        while IFS= read -r path; do
            detected+=("${path}")
        done < <(
            compgen -G '/dev/ttyACM*' || true
            compgen -G '/dev/ttyUSB*' || true
        )
    fi

    (( ${#detected[@]} == 3 )) \
        || die "triple 模式需要恰好 3 个串口，当前发现 ${#detected[@]} 个；请设置 TACTILE_PORTS"

    local -A seen=()
    local -a clean=()
    for path in "${detected[@]}"; do
        path="${path//[[:space:]]/}"
        [[ -z "${seen[${path}]:-}" ]] || die "串口重复：${path}"
        seen["${path}"]=1
        [[ -c "${path}" ]] || die "串口不存在：${path}"
        [[ -r "${path}" && -w "${path}" ]] \
            || die "串口不可读写：${path}（检查 dialout 权限）"
        clean+=("${path}")
    done
    local IFS=','
    printf '%s' "${clean[*]}"
}

check_camera() {
    if systemctl is-active --quiet "${CAMERA_SERVICE}"; then
        info "camera systemd service active: ${CAMERA_SERVICE}"
    else
        warn "camera service inactive; attempting restart: ${CAMERA_SERVICE}"
        sudo systemctl restart "${CAMERA_SERVICE}"
        sleep 2
        systemctl is-active --quiet "${CAMERA_SERVICE}" \
            || die "camera service failed to start; run: sudo systemctl status ${CAMERA_SERVICE}"
        info "camera systemd service restarted"
    fi
    port_listening "${CAMERA_PORT}" \
        || die "camera service is active but TCP ${CAMERA_PORT} is not listening"
    info "camera TCP ${CAMERA_PORT} listening"
}

status() {
    printf '%s\n' "SONIC G1 service status"
    if systemctl is-active --quiet "${CAMERA_SERVICE}"; then
        info "camera service active"
    else
        warn "camera service inactive"
    fi
    if port_listening "${CAMERA_PORT}"; then
        info "camera TCP ${CAMERA_PORT} listening"
    else
        warn "camera TCP ${CAMERA_PORT} not listening"
    fi
    if session_exists; then
        info "tactile tmux active: ${SESSION_NAME}"
    else
        warn "tactile tmux not running"
    fi
    if port_listening "${TACTILE_PORT}"; then
        info "tactile TCP ${TACTILE_PORT} listening"
    else
        warn "tactile TCP ${TACTILE_PORT} not listening"
    fi
    ip -4 -br addr | grep '192\.168\.123\.' || warn "no 192.168.123.x address found"
}

start() {
    local attach=0
    if [[ "${1:-}" == "--attach" ]]; then
        attach=1
        shift
    fi
    (( $# == 0 )) || die "unknown start arguments: $*"

    command -v tmux >/dev/null 2>&1 || die "tmux is not installed"
    command -v ss >/dev/null 2>&1 || die "ss is not installed"
    command -v "${TACTILE_PYTHON}" >/dev/null 2>&1 \
        || die "Python not found: ${TACTILE_PYTHON}"
    [[ -f "${ROOT}/JuQiao/scripts/tactile_publisher.py" ]] \
        || die "missing ${ROOT}/JuQiao/scripts/tactile_publisher.py"
    "${TACTILE_PYTHON}" -c 'import serial, zmq, msgpack' \
        || die "Python is missing serial/zmq/msgpack dependencies"

    check_camera
    local ports
    ports="$(detect_tactile_ports)"
    info "tactile ports: ${ports}"

    session_exists && die "tmux session already exists; run: $0 attach"
    if pgrep -af '[t]actile_publisher.py' >/dev/null 2>&1; then
        pgrep -af '[t]actile_publisher.py' >&2 || true
        die "an existing tactile publisher is already running"
    fi
    port_listening "${TACTILE_PORT}" \
        && die "TCP ${TACTILE_PORT} is already occupied"

    local command
    printf -v command \
        'cd %q && exec %q JuQiao/scripts/tactile_publisher.py --tactile-mode triple --ports %q --zmq-host 0.0.0.0 --zmq-port %q' \
        "${ROOT}" "${TACTILE_PYTHON}" "${ports}" "${TACTILE_PORT}"
    tmux new-session -d -s "${SESSION_NAME}" -n tactile bash -lc "${command}"
    tmux set-option -t "${SESSION_NAME}" -g mouse on >/dev/null

    local elapsed=0
    while (( elapsed < 15 )); do
        port_listening "${TACTILE_PORT}" && break
        session_exists || die "tactile process exited; inspect its terminal output"
        sleep 1
        ((elapsed += 1))
    done
    port_listening "${TACTILE_PORT}" \
        || die "tactile publisher did not listen on TCP ${TACTILE_PORT} within 15s"

    info "G1 camera and tactile services started"
    printf 'Attach logs: tmux attach -t %s\n' "${SESSION_NAME}"
    if (( attach == 1 )); then
        exec tmux attach -t "${SESSION_NAME}"
    fi
}

attach() {
    session_exists || die "tmux session ${SESSION_NAME} does not exist"
    exec tmux attach -t "${SESSION_NAME}"
}

stop() {
    if session_exists; then
        tmux kill-session -t "${SESSION_NAME}"
        info "tactile publisher stopped"
    else
        warn "tactile publisher tmux was not running"
    fi
    info "camera systemd service left running (shared service)"
}

subcommand="${1:-start}"
if (( $# > 0 )); then
    shift
fi
case "${subcommand}" in
    start) start "$@" ;;
    status) (( $# == 0 )) || die "status takes no arguments"; status ;;
    attach) (( $# == 0 )) || die "attach takes no arguments"; attach ;;
    stop) (( $# == 0 )) || die "stop takes no arguments"; stop ;;
    -h|--help|help) usage ;;
    *) die "unknown command: ${subcommand}" ;;
esac
