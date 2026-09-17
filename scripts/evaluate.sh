#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:?usage: evaluate.sh CONFIG}
CANVAS_VLN_GPUS=${CANVAS_VLN_GPUS:-1}
source "$(dirname "${BASH_SOURCE[0]}")/runtime_env.sh"

cd "$CODE_ROOT"
exec "$TORCHRUN" --standalone --nproc-per-node "$CANVAS_VLN_GPUS" \
  -m canvas_vln.evaluate --config "$CONFIG"
