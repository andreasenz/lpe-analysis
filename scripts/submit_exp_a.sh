#!/bin/bash
# Exp A: Absolute Position Regression — fast (CPU only, no images)
#SBATCH --job-name=pe_exp_a
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/exp_a_%A_%a.out
#SBATCH --array=0-4

MODELS=(vit-b16 vit-l16 deit-s deit-b beit-b)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

cd "$(dirname "$0")/.."
source activate pe_env

python -m src.experiments.exp_a_position_regression \
    --model "$MODEL" \
    --out "results/exp_a_${MODEL}.csv"
