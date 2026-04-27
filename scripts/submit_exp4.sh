#!/bin/bash
# Exp 4: Layer-wise Prior Emergence (~1 h per model on GPU)
# Usage:
#   bash scripts/submit_exp4.sh
#   bash scripts/submit_exp4.sh --model vit-b16 --parallel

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
  OUT="results/exp4_layerwise_${MODEL}.csv"
  LOG="logs/exp4_${MODEL}.log"
  echo "[exp4] $MODEL -> $OUT"
  CMD="python -m src.experiments.exp4_layerwise --model $MODEL --n_images $N_IMAGES --out $OUT"
  if [[ $PARALLEL -eq 1 ]]; then
    $CMD >"$LOG" 2>&1 & pids+=($!)
  else
    $CMD 2>&1 | tee "$LOG"
  fi
done
if [[ $PARALLEL -eq 1 ]]; then wait_pids "${pids[@]}"; fi
