#!/bin/bash
# Exp 1: PE-Prior Characterization (~2 h per model on GPU)
# Usage:
#   bash scripts/submit_exp1.sh
#   bash scripts/submit_exp1.sh --model vit-b16
#   bash scripts/submit_exp1.sh --n_images 200   # quick smoke-test

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh

MODELS=(vit-b16 vit-l16 deit-s deit-b)
N_IMAGES=1000; N_BOOTSTRAP=1000; PARALLEL=0; FILTER=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --model)       FILTER="$2";       shift 2 ;;
    --n_images)    N_IMAGES="$2";     shift 2 ;;
    --n_bootstrap) N_BOOTSTRAP="$2";  shift 2 ;;
    --parallel)    PARALLEL=1;        shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done
[[ -n "$FILTER" ]] && MODELS=("$FILTER")

pids=()
for MODEL in "${MODELS[@]}"; do
  OUT="results/exp1_${MODEL}.csv"
  LOG="logs/exp1_${MODEL}.log"
  echo "[exp1] $MODEL -> $OUT"
  CMD="python -m src.experiments.exp1_pe_prior --model $MODEL --n_images $N_IMAGES --n_bootstrap $N_BOOTSTRAP --out $OUT"
  if [[ $PARALLEL -eq 1 ]]; then
    $CMD >"$LOG" 2>&1 & pids+=($!)
  else
    $CMD 2>&1 | tee "$LOG"
  fi
done
if [[ $PARALLEL -eq 1 ]]; then wait_pids "${pids[@]}"; fi
