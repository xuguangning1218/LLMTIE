#!/usr/bin/env bash
# The help text below also documents the variants in this script.
## Usage: bash scripts/train.sh [--seed N] [--variant NAME] [--config PATH] [--output-dir PATH]
##
## full             Text + GridSat + TIGGE with language LoRA rank 16. Default.
## textual          Text only, including the retrieved discussion.
## gridsat          GridSat satellite imagery only.
## tigge            TIGGE meteorological fields only.
## gridsat_tigge     GridSat + TIGGE.
## textual_tigge     Text + TIGGE.
## textual_gridsat   Text + GridSat.
## lora_r8           All modalities with language LoRA rank 8.
## lora_r64          All modalities with language LoRA rank 64.
## fix_vit           All modalities with both ViT encoders frozen.
##                   The language adapter, projections, and regression head still train.
##
## Vision LoRA uses rank 32. The default training seed is 42. All seeds and
## variants use the same fixed cyclone split.
## Set GPU_ID to select a GPU, or set CUDA_VISIBLE_DEVICES directly.

set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    sed -n 's/^## \{0,1\}//p' "${BASH_SOURCE[0]}"
    exit 0
fi

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID:-0}}"
exec "${PYTHON_BIN:-python}" "$project_root/main.py" --mode train "$@"
