#!/bin/bash
# Exp 5: Ablation Accuracy (~8 h per model, largest job)
# Usage:
#   bash scripts/submit_exp5.sh
#   bash scripts/submit_exp5.sh --model vit-b16 --n_images 100 --n_seeds 2

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh

MODELS=(vit-b16 vit-l16 deit-s deit-b)
N_IMAGES=500; N_SEEDS=5; PARALLEL=0; FILTER=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --model)    FILTER="$2";    shift 2 ;;
    --n_images) N_IMAGES="$2";  shift 2 ;;
    --n_seeds)  N_SEEDS="$2";   shift 2 ;;
    --parallel) PARALLEL=1;     shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done
[[ -n "$FILTER" ]] && MODELS=("$FILTER")

pids=()
for MODEL in "${MODELS[@]}"; do
  OUT="results/exp5_ablation_${MODEL}.csv"
  LOG="logs/exp5_${MODEL}.log"
  echo "[exp5] $MODEL -> $OUT"
  CMD="python -m src.experiments.exp5_ablation --model $MODEL --n_images $N_IMAGES --n_seeds $N_SEEDS --out $OUT"
  if [[ $PARALLEL -eq 1 ]]; then
    $CMD >"$LOG" 2>&1 & pids+=($!)
  else
    $CMD 2>&1 | tee "$LOG"
  fi
done
if [[ $PARALLEL -eq 1 ]]; then wait_pids "${pids[@]}"; fi
