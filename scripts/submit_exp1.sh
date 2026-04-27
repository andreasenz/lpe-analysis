#!/bin/bash
# Exp 1: PE-Prior Characterization — 1 job per model
#SBATCH --job-name=pe_exp1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/exp1_%A_%a.out
#SBATCH --array=0-4

MODELS=(vit-b16 vit-l16 deit-s deit-b beit-b)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

cd "$(dirname "$0")/.."
source activate pe_env   # adjust to your conda/venv name

python -m src.experiments.exp1_pe_prior \
    --model "$MODEL" \
    --n_images 1000 \
    --n_bootstrap 1000 \
    --out "results/exp1_${MODEL}.csv"
