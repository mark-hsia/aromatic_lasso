#!/bin/bash
#SBATCH --job-name=aa_manager
#SBATCH --account=robustelli
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/manager_%j.out
#SBATCH --mail-type=FAIL
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate hps
export AA_ROOT="$SLURM_SUBMIT_DIR"
python scripts/manager.py "$@"
