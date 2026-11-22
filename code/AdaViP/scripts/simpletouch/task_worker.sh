#!/usr/bin/env bash
set -euo pipefail
task_config="${1:?config}"
task_mode="${2:?preflight or train}"
source "${SIMPLETOUCH_SOURCE:?}/scripts/simpletouch/env.sh"
child=''
stop_worker() {
    touch "${UVIP_STOP_FILE}"
    if [[ -n "$child" ]]; then kill -USR1 "$child" 2>/dev/null || true; fi
}
trap stop_worker USR1 TERM
run_child() {
    [[ ! -f "$UVIP_STOP_FILE" ]] || return 75
    "$@" &
    child=$!
    local result=0
    while true; do
        if wait "$child"; then result=0; break; else result=$?; fi
        if ! kill -0 "$child" 2>/dev/null; then break; fi
    done
    child=''
    [[ ! -f "$UVIP_STOP_FILE" ]] || return 75
    return "$result"
}
if [[ "$task_mode" == preflight ]]; then
    run_child "$SIMPLETOUCH_PYTHON" -m adavip.simpletouch.run --config "$task_config" --mode preflight
    exit $?
fi
run_child "$SIMPLETOUCH_PYTHON" -m adavip.simpletouch.run --config "$task_config" --mode labels
# Read paths without shell evaluation of config contents.
mapfile -t cfg_values < <("$SIMPLETOUCH_PYTHON" - "$task_config" <<'PY'
import json,sys
c=json.load(open(sys.argv[1]))
for key in ('task','data_root','future_cache','t3_path'):
    print(c[key])
PY
)
run_child "$SIMPLETOUCH_PYTHON" -m adavip.simpletouch.native_command scripts/univtac/cache_t3_latents.py \
    --task "${cfg_values[0]}" --data-root "${cfg_values[1]}" --output-root "${cfg_values[2]}" \
    --tactile-encoder "${cfg_values[3]}" --pool-grid 6 --batch-size 16 \
    --tactile-preprocess-profile univtac_task_rgb_train_ep0_49_r256_cc224_v1
run_child "$SIMPLETOUCH_PYTHON" -m adavip.simpletouch.run --config "$task_config" --mode train
