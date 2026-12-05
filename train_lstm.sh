#!/bin/bash
#SBATCH --job-name=lstm_training
#SBATCH --account=ai4200-001-2026f
#SBATCH --partition=gpu-warp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=amd
#SBATCH --time=03:00:00
#SBATCH --output=lstm_training_%j.log

set -e

cd "$SLURM_SUBMIT_DIR"
source ../ai4200-p1/bin/activate

python -u train.py --batch-size 1024 --epochs 20 --lr 0.001