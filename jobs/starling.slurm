#!/bin/bash
#SBATCH --job-name=aa_starling
#SBATCH --account=robustelli
#SBATCH --partition=preempt_robust
#SBATCH --nodelist=turing01
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/starling_%j.out
cd "$SLURM_SUBMIT_DIR"; source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate starling
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python scripts/starling_worker.py
