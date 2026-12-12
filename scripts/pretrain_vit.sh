#!/usr/bin/env bash
# Train both encoders, then export them and fit their LLMTIE CLS statistics.
# Usage: bash scripts/pretrain_vit.sh [--config PATH]
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID:-0}}"
exec "${PYTHON_BIN:-python}" -m pretrain_vit.train "$@"
