#!/usr/bin/env bash
set -euo pipefail
: "${TMPDIR:?}" "${1:?}"
mkdir -p "$TMPDIR"
"$1" -c 'import json; from adavip.manifeel.training_runtime import check_dataloader_ipc; print(json.dumps(check_dataloader_ipc(timeout_seconds=120)), flush=True)'
exec "$@"
