#!/bin/bash
#SBATCH --job-name=pe_exp2
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/exp2_%A_%a.out
#SBATCH --array=0-4

MODELS=(vit-b16 vit-l16 deit-s deit-b beit-b)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

cd "$(dirname "$0")/.."
source activate pe_env

python -m src.experiments.exp2_spatial_structure \
    --model "$MODEL" \
    --n_images 200 \
    --out_roll "results/exp2_roll_${MODEL}.csv" \
    --out_grid "results/exp2_grid_${MODEL}.csv"
