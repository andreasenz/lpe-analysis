#!/bin/bash
# Exp 2: Spatial Structure of the Prior (run after exp1)
# Usage:
#   bash scripts/submit_exp2.sh
#   bash scripts/submit_exp2.sh --model vit-b16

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
  OUT_ROLL="results/exp2_roll_${MODEL}.csv"
  OUT_GRID="results/exp2_grid_${MODEL}.csv"
  LOG="logs/exp2_${MODEL}.log"
  echo "[exp2] $MODEL -> $OUT_ROLL  $OUT_GRID"
  CMD="python -m src.experiments.exp2_spatial_structure --model $MODEL --n_images $N_IMAGES --out_roll $OUT_ROLL --out_grid $OUT_GRID"
  if [[ $PARALLEL -eq 1 ]]; then
    $CMD >"$LOG" 2>&1 & pids+=($!)
  else
    $CMD 2>&1 | tee "$LOG"
  fi
done
if [[ $PARALLEL -eq 1 ]]; then wait_pids "${pids[@]}"; fi
