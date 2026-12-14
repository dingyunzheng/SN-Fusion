#!/usr/bin/env bash
set -euo pipefail

# Single-GPU training example (pass -c 0,1 for multi-GPU DDP)
python main.py \
  --config configs/default.yml \
  --cuda 0 \
  --mode train \
  --recode
