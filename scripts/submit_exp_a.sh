#!/bin/bash
# Exp A: Absolute Position Regression (CPU-only, ~2 min per model)
# Usage:
#   bash scripts/submit_exp_a.sh              # all models, sequential
#   bash scripts/submit_exp_a.sh --model vit-b16
#   bash scripts/submit_exp_a.sh --parallel   # all models, background jobs

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh

MODELS=(vit-b16 vit-l16 deit-s deit-b mae-b)
PARALLEL=0; FILTER=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --model)    FILTER="$2"; shift 2 ;;
    --parallel) PARALLEL=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done
[[ -n "$FILTER" ]] && MODELS=("$FILTER")

pids=()
for MODEL in "${MODELS[@]}"; do
  OUT="results/exp_a_${MODEL}.csv"
  LOG="logs/exp_a_${MODEL}.log"
  echo "[exp_a] $MODEL -> $OUT"
  CMD="python -m src.experiments.exp_a_position_regression --model $MODEL --out $OUT"
  if [[ $PARALLEL -eq 1 ]]; then
    $CMD >"$LOG" 2>&1 & pids+=($!)
  else
    $CMD 2>&1 | tee "$LOG"
  fi
done
if [[ $PARALLEL -eq 1 ]]; then wait_pids "${pids[@]}"; fi
