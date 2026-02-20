#!/usr/bin/env bash
set -euo pipefail

CFG="${1:?Usage: bash train.sh <config.yaml>}"

python train_mae.py "$CFG"
python train_clip.py "$CFG"