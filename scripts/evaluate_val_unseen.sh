#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/runtime_env.sh"

bash "$SCRIPT_DIR/evaluate.sh" configs/eval_r2r_val_unseen.yaml
bash "$SCRIPT_DIR/evaluate.sh" configs/eval_rxr_en_val_unseen.yaml

"$PYTHON_BIN" "$SCRIPT_DIR/recompute_eval_metrics.py" \
  --eval-dir results/eval/canvas_vln/rxr_en_val_unseen \
  --splits val_unseen \
  --reachable-exclusions configs/subsets/rxr_val_unseen_geodesic_invalid.json
