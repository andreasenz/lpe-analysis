#!/bin/bash
# Run the full evaluation pipeline (no SLURM).
#
# Sequential mode (default, single GPU):
#   bash scripts/run_all.sh
#
# Parallel mode (one model per GPU, N_GPU must match number of available GPUs):
#   bash scripts/run_all.sh --parallel
#
# Smoke-test (tiny data, quick sanity check):
#   bash scripts/run_all.sh --smoke

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh

PARALLEL_FLAG=""; SMOKE=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --parallel) PARALLEL_FLAG="--parallel"; shift ;;
    --smoke)    SMOKE=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# Smoke-test overrides shrink dataset sizes for a quick end-to-end check
if [[ $SMOKE -eq 1 ]]; then
  echo "=== SMOKE TEST MODE (small data) ==="
  EXTRA1="--n_images 50 --n_bootstrap 100"
  EXTRA2="--n_images 20"
  EXTRA3="--n_images 50 --n_bootstrap 100"
  EXTRA4="--n_images 20"
  EXTRA5="--n_images 50 --n_seeds 2"
  EXTRA6="--n_images 20"
  EXTRA7="--n_seeds 2"
  EXTRAC="--n_images 50"
  EXTRAD="--n_images 50 --n_bootstrap 100"
  FINETUNE_SMOKE="--epochs 1 --n_samples 1000"
else
  EXTRA1=""; EXTRA2=""; EXTRA3=""
  EXTRA4=""; EXTRA5=""; EXTRA6=""; EXTRA7=""; EXTRAC=""
  EXTRAD=""; FINETUNE_SMOKE=""
fi

echo "================================================"
echo " PE Analysis — Full Pipeline"
echo " parallel=$([[ -n $PARALLEL_FLAG ]] && echo yes || echo no)"
echo " smoke=$SMOKE"
echo "================================================"

# ── Wave 0: finetune checkpoints (must finish before exp_b / exp_d) ────────
echo ""
echo "▶ Wave 0 (finetune — skip if checkpoints already exist)"

if [[ ! -d checkpoints/vit-b16-cifar100 ]]; then
  echo "  Finetuning on CIFAR-100 ..."
  python scripts/finetune_cifar100.py $FINETUNE_SMOKE \
      --out_dir checkpoints/vit-b16-cifar100
else
  echo "  checkpoints/vit-b16-cifar100 exists — skipping finetune"
fi

if [[ ! -d checkpoints/vit-b16-places365 ]]; then
  echo "  Finetuning on Places365 ..."
  # Provide --data_root or --hf_dataset as appropriate for your environment.
  # Example with HF mirror (small, no local data needed):
  # python scripts/finetune_places365.py --hf_dataset leonardPKU/places365_standard \
  #     $FINETUNE_SMOKE --out_dir checkpoints/vit-b16-places365
  echo "  WARNING: Places365 checkpoint not found. Run finetune_places365.py manually."
  echo "           See scripts/finetune_places365.py --help for options."
else
  echo "  checkpoints/vit-b16-places365 exists — skipping finetune"
fi

# ── Wave 1: fully independent experiments ──────────────────────────────────
echo ""
echo "▶ Wave 1 (independent)"

bash scripts/submit_exp_a.sh $PARALLEL_FLAG
bash scripts/submit_exp1.sh  $PARALLEL_FLAG $EXTRA1
bash scripts/submit_exp3.sh  $EXTRA3
bash scripts/submit_exp4.sh  $PARALLEL_FLAG $EXTRA4
bash scripts/submit_exp5.sh  $PARALLEL_FLAG $EXTRA5
bash scripts/submit_exp7.sh  $PARALLEL_FLAG $EXTRA7
bash scripts/submit_exp_c.sh $PARALLEL_FLAG $EXTRAC

# Exp B: PE geometry (all variants; random model needs no checkpoint)
for VARIANT in \
    "vit-b16:learned" \
    "vit-b16:sinusoidal" \
    "vit-b16:constant" \
    "vit-b16-random:learned" \
    "vit-b16-cifar100:learned" \
    "vit-b16-places365:learned"
do
  MODEL="${VARIANT%%:*}"
  PE="${VARIANT##*:}"
  TAG="${MODEL}_${PE}"
  python -m src.experiments.exp_b_pe_geometry \
      --model "$MODEL" --pe_variant "$PE" \
      --out_patches  "results/exp_b_patches_${TAG}.csv" \
      --out_pairwise "results/exp_b_pairwise_${TAG}.csv" \
      || echo "  WARNING: exp_b failed for ${TAG} (checkpoint missing?)"
done

# Exp D: KL-prior robustness across all variants
python -m src.experiments.exp_d_robustness $EXTRAD \
    --out results/exp_d_robustness.csv

# ── Wave 2: depends on wave 1 ──────────────────────────────────────────────
echo ""
echo "▶ Wave 2 (requires exp1 and exp5)"

bash scripts/submit_exp2.sh $PARALLEL_FLAG $EXTRA2
bash scripts/submit_exp6.sh $PARALLEL_FLAG $EXTRA6

# ── Generate all paper figures and tables ─────────────────────────────────
echo ""
echo "▶ Generating figures"
python analysis/plot_paper.py

echo ""
echo "================================================"
echo " All done.  Figures in: figures/"
echo " Logs in:   logs/"
echo "================================================"
