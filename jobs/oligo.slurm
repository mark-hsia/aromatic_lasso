#!/bin/bash
#SBATCH --job-name=aa_oligo
#SBATCH --output=logs/oligo_%j.out
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --mail-type=END,FAIL
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate hps
export HPST_SALT_TAG=hs500
export HPST_Z_MULT=${HPST_Z_MULT:-20}
cd "$SLURM_SUBMIT_DIR"
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l); echo "gpus: $NGPU, runs: $#"
i=0; for s in "$@"; do g=$((i % NGPU)); echo "  $s -> GPU $g"; CUDA_VISIBLE_DEVICES=$g timeout 47h python scripts/26_oligo.py "$s" > "logs/oligo_${SLURM_JOB_ID}_${s//:/_}.log" 2>&1 & i=$((i+1)); done
wait
if python scripts/26_oligo.py --check "$@"; then echo "all complete"; elif [ "${SLURM_RESTART_COUNT:-0}" -lt 20 ]; then echo "incomplete -> requeue"; scontrol requeue "$SLURM_JOB_ID"; else echo "incomplete after 20 restarts; giving up"; fi
