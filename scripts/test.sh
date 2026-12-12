#!/usr/bin/env bash
# Evaluate the published checkpoint, or pass --checkpoint for a locally trained run.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID:-0}}"
exec "${PYTHON_BIN:-python}" "$project_root/main.py" --mode test "$@"
