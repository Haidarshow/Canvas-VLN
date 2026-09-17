#!/usr/bin/env bash
set -euo pipefail

RXR_ROOT=${1:-data/raw/rxr}
source "$(dirname "${BASH_SOURCE[0]}")/runtime_env.sh"

cd "$CODE_ROOT"
exec "$PYTHON_BIN" -m canvas_vln.prepare_rxr "$RXR_ROOT"
