#!/bin/bash
# Exp 3: Cross-Model Comparison (loads each model sequentially, ~8 h total)
# Usage:
#   bash scripts/submit_exp3.sh
#   bash scripts/submit_exp3.sh --n_images 200

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh

N_IMAGES=1000; N_BOOTSTRAP=1000
while [[ $# -gt 0 ]]; do
  case $1 in
    --n_images)    N_IMAGES="$2";    shift 2 ;;
    --n_bootstrap) N_BOOTSTRAP="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

OUT="results/exp3_cross_model.csv"
LOG="logs/exp3.log"
echo "[exp3] all models -> $OUT"
python -m src.experiments.exp3_cross_model \
  --n_images "$N_IMAGES" --n_bootstrap "$N_BOOTSTRAP" --out "$OUT" \
  2>&1 | tee "$LOG"
