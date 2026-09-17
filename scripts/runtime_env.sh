#!/usr/bin/env bash

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

CANVAS_VLN_ENV_ROOT=${CANVAS_VLN_ENV_ROOT:-"$REPO_ROOT/.venv"}
PYTHON_BIN=${CANVAS_VLN_PYTHON:-"$CANVAS_VLN_ENV_ROOT/bin/python"}
TORCHRUN=${CANVAS_VLN_TORCHRUN:-"$CANVAS_VLN_ENV_ROOT/bin/torchrun"}

export HF_HOME=${HF_HOME:-"$REPO_ROOT/.cache/huggingface"}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-"$REPO_ROOT/.cache/triton"}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-"$REPO_ROOT/.cache/torch_extensions"}
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/baselines/InternNav${PYTHONPATH:+:$PYTHONPATH}"
CODE_ROOT="$REPO_ROOT"
