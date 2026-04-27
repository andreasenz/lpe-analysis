#!/bin/bash
#SBATCH --job-name=pe_exp4
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/exp4_%A_%a.out
#SBATCH --array=0-4

MODELS=(vit-b16 vit-l16 deit-s deit-b beit-b)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

cd "$(dirname "$0")/.."
source activate pe_env

python -m src.experiments.exp4_layerwise \
    --model "$MODEL" \
    --n_images 200 \
    --out "results/exp4_layerwise_${MODEL}.csv"
