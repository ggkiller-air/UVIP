#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/env.sh"
config="${1:?recipe JSON required}"
stage="${2:?teacher, labels, student or prepare required}"
shift 2
command=( -m gr00t.uvip.launch --config "$config" --stage "$stage"
  --output-root "$UVIP_OUTPUT_ROOT" --dataset-root "$UVIP_DATA_ROOT"
  --base-model "$UVIP_BASE_MODEL" --backbone "$GR00T_BACKBONE_NAME" "$@" )
if [[ "$stage" == teacher || "$stage" == student ]] && [[ "${UVIP_GPUS:-1}" -gt 1 ]]; then
  exec "$UVIP_PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$UVIP_GPUS" "${command[@]}"
else
  exec "$UVIP_PYTHON" "${command[@]}"
fi
