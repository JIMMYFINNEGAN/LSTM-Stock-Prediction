#!/bin/bash
#SBATCH --job-name=chronos_training
#SBATCH --account=ai4200-001-2026f
#SBATCH --partition=gpu-warp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=amd
#SBATCH --time=03:00:00
#SBATCH --output=chronos_training_%j.log

set -e

cd "$SLURM_SUBMIT_DIR"
source ../ai4200-p1/bin/activate

python -u train_chronos.py --train-samples 1000000 --val-samples 10000 --steps 10000 --batch-size 256