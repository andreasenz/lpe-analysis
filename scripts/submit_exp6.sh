#!/bin/bash
# Exp 6: OOD Spatial Bias (run after exp5)
# Usage:
#   bash scripts/submit_exp6.sh
#   bash scripts/submit_exp6.sh --model vit-b16

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh

MODELS=(vit-b16 vit-l16 deit-s deit-b)
N_IMAGES=200; PARALLEL=0; FILTER=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --model)    FILTER="$2";    shift 2 ;;
    --n_images) N_IMAGES="$2";  shift 2 ;;
    --parallel) PARALLEL=1;     shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done
[[ -n "$FILTER" ]] && MODELS=("$FILTER")

pids=()
for MODEL in "${MODELS[@]}"; do
  OUT="results/exp6_ood_bias_${MODEL}.csv"
  LOG="logs/exp6_${MODEL}.log"
  echo "[exp6] $MODEL -> $OUT"
  CMD="python -m src.experiments.exp6_ood_bias --model $MODEL --n_images $N_IMAGES --out $OUT"
  if [[ $PARALLEL -eq 1 ]]; then
    $CMD >"$LOG" 2>&1 & pids+=($!)
  else
    $CMD 2>&1 | tee "$LOG"
  fi
done
if [[ $PARALLEL -eq 1 ]]; then wait_pids "${pids[@]}"; fi
