#!/bin/bash
# Exp 5: Ablation — largest job (5000 images × 5 seeds per model)
#SBATCH --job-name=pe_exp5
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/exp5_%A_%a.out
#SBATCH --array=0-4

MODELS=(vit-b16 vit-l16 deit-s deit-b beit-b)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

cd "$(dirname "$0")/.."
source activate pe_env

python -m src.experiments.exp5_ablation \
    --model "$MODEL" \
    --n_images 500 \
    --n_seeds 5 \
    --out "results/exp5_ablation_${MODEL}.csv"
