#!/bin/bash
#SBATCH --job-name=aa_slab
#SBATCH --account=robustelli
#SBATCH --partition=preempt_robust
#SBATCH --nodelist=turing01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --output=logs/pack_%j.out
#SBATCH --error=logs/pack_%j.err
#SBATCH --mail-type=END,FAIL

# Packs one turing node (8 GPUs) with HPS-T runs at 500 mM salt, Z x15.
# HPST_RUNLIST is a semicolon list of variant:T tokens, priority first;
# the scheduler launches up to (visible GPU count) at once and queues the
# rest, starting each queued run as a GPU frees. Priority 260-360 wide
# spacing leads; cold-flank 270/280/300 fills spare capacity.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate hps

export HPST_SALT_TAG=hs500
export HPST_Z_MULT=${HPST_Z_MULT:-20}

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "host    : $(hostname)"
echo "gpus    : $NGPU"
echo "salt    : 500 mM (ldby 0.434 nm)   Z_MULT: $HPST_Z_MULT"
echo "runlist : $HPST_RUNLIST"
echo "started : $(date)"

END=$(scontrol show job "$SLURM_JOB_ID" | tr ' ' '\n' | grep '^EndTime=' | cut -d= -f2 | head -1)
BUDGET=$(python - "$END" << 'PY'
import sys
from datetime import datetime
try:
    h = (datetime.strptime(sys.argv[1], '%Y-%m-%dT%H:%M:%S') - datetime.now()).total_seconds()/3600 - 0.6
except Exception:
    h = 46.0
print(f'{max(0.25, min(h, 70.0)):.2f}')
PY
)
echo "budget  : ${BUDGET} h per run"

IFS=';' read -ra RUNS <<< "$HPST_RUNLIST"
declare -A GPU_PID          # gpu index -> pid currently on it
launch() {                  # $1=gpu $2=variant $3=T $4=replicate
  local g=$1 V=$2 T=$3 R=${4:-0}
  local rsfx=""; [ "$R" != "0" ] && rsfx="_r$(printf %02d "$R")"
  local log="logs/pack_${SLURM_JOB_ID}_${V}_T${T}${rsfx}_z${HPST_Z_MULT}.log"
  echo "  GPU $g <- ${V} T${T} rep${R}  -> $log"
  CUDA_VISIBLE_DEVICES=$g python scripts/22_slab.py --variant "$V" --temperature "$T" \
      --replicate "$R" --steps 1000000000 --max-hours "$BUDGET" >> "$log" 2>&1 &
  GPU_PID[$g]=$!
}

# fill all GPUs, then as any finishes, start the next queued run
idx=0
# prime: one run per GPU
for ((g=0; g<NGPU && idx<${#RUNS[@]}; g++)); do
  tok="${RUNS[$idx]}"; IFS=: read -r _V _T _R <<< "$tok"; launch "$g" "$_V" "$_T" "${_R:-0}"; idx=$((idx+1))
done
# service loop
while (( idx < ${#RUNS[@]} )) || (( ${#GPU_PID[@]} > 0 )); do
  for g in "${!GPU_PID[@]}"; do
    if ! kill -0 "${GPU_PID[$g]}" 2>/dev/null; then
      wait "${GPU_PID[$g]}" 2>/dev/null && echo "  done on GPU $g" || echo "  FAILED on GPU $g"
      unset 'GPU_PID[$g]'
      if (( idx < ${#RUNS[@]} )); then
        tok="${RUNS[$idx]}"; IFS=: read -r _V _T _R <<< "$tok"; launch "$g" "$_V" "$_T" "${_R:-0}"; idx=$((idx+1))
      fi
    fi
  done
  sleep 30
done

echo "finished: $(date)"
