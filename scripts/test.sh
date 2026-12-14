#!/usr/bin/env bash
set -euo pipefail

CKPT_PATH="${1:-checkpoints/model_current.pth}"

python main.py \
  --config configs/default.yml \
  --cuda 0 \
  --mode test \
  --path "${CKPT_PATH}" \
  --recode
