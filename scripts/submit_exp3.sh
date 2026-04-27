#!/bin/bash
# Exp 3: Cross-model comparison — single job (loads each model sequentially)
#SBATCH --job-name=pe_exp3
#SBATCH --time=08:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/exp3_%j.out

cd "$(dirname "$0")/.."
source activate pe_env

python -m src.experiments.exp3_cross_model \
    --n_images 1000 \
    --n_bootstrap 1000 \
    --out results/exp3_cross_model.csv
