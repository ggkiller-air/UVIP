#!/usr/bin/env bash
set -Eeuo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${UNIVLAT_WORKSPACE:?Set UNIVLAT_WORKSPACE to the directory containing data/ and models/}"
workspace_root="$UNIVLAT_WORKSPACE"
timestamp="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
exp_name="sweep__openpi__univlat_absolute__seed42__8gpu__20k__${timestamp}"
log_dir="${workspace_root}/outputs/_train_logs"
log_path="${log_dir}/071_openpi_sweep_univlat_absolute_8gpu_20k_${timestamp}.log"
status_path="${log_path}.exit_status"
checkpoint_root="${workspace_root}/outputs/sweep/openpi"

mkdir -p "${log_dir}"

record_exit() {
    local train_status=$?
    printf '%s\n' "${train_status}" >"${status_path}"
}
trap record_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_LEROBOT_HOME="${workspace_root}/data"
export OPENPI_DATA_HOME="${workspace_root}/models/openpi/openpi-cache"
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1

cd "${repo_root}"

# Fail before allocating GPUs unless the exact production configuration is active.
.venv/bin/python - <<'PY'
from openpi.training import config

c = config.get_config("pi05_sonic_jepa_absolute")
m = c.model
expected = {
    "use_tactile": True,
    "use_tactile_dream": True,
    "dream_state": True,
    "dream_vision": True,
    "use_tactile_temporal": True,
    "tactile_history_length": 4,
    "use_delta_targets": False,
    "action_horizon": 40,
    "action_dim": 78,
}
for key, wanted in expected.items():
    actual = getattr(m, key)
    if actual != wanted:
        raise SystemExit(f"CONFIG MISMATCH: {key}={actual!r}, expected {wanted!r}")
print("CONFIG_ASSERTIONS_OK", expected, flush=True)
PY

test "$(sha256sum "${workspace_root}/data/desk_sweep/meta/tasks.jsonl" | cut -d' ' -f1)" = \
    "334dcb7476c6ad8ddb9b17cfc432eb33aed6a276fde4799b8d7424fdb888e09d"
test "$(sha256sum "${workspace_root}/data/desk_sweep/meta/modality.json" | cut -d' ' -f1)" = \
    "93ac22f4035ab46c406a11bfbee107fc10b1682b1fc93ba711e7e6197c72ac1c"

{
    echo "RUN_CONFIG=pi05_sonic_jepa_absolute"
    echo "TARGETS=tactile:absolute,state:absolute,vision:absolute"
    echo "LAMBDAS=tactile:0.05,state:0.005,vision:0.005"
    echo "GLOBAL_BATCH=64"
    echo "FSDP_DEVICES=8"
    echo "NUM_TRAIN_STEPS=20000"
    echo "EXP_NAME=${exp_name}"
    echo "GIT_HEAD=$(git rev-parse HEAD)"
    sha256sum src/openpi/training/config.py src/openpi/training/sonic_config_test.py
} | tee "${log_path}"

.venv/bin/python scripts/train.py pi05_sonic_jepa_absolute \
    --exp-name "${exp_name}" \
    --project-name univlat \
    --checkpoint-base-dir "${checkpoint_root}" \
    --weight-loader.params-path "${workspace_root}/models/openpi/openpi-assets/checkpoints/pi05_base/params" \
    --batch-size 64 \
    --num-workers 32 \
    --num-train-steps 20000 \
    --save-interval 2500 \
    --keep-period 2500 \
    --eval-interval 2500 \
    --val-ratio 0.05 \
    --val-batches 8 \
    --fsdp-devices 8 \
    --lr-schedule.warmup-steps 1000 \
    --lr-schedule.peak-lr 5e-5 \
    --lambda-tactile 0.05 \
    --lambda-state 0.005 \
    --lambda-vision 0.005 \
    2>&1 | tee -a "${log_path}"
