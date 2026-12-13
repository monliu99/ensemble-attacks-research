#!/bin/bash
#SBATCH --job-name=diversity
#SBATCH --account=cpsc4710
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/controlled-diversity-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export PYTHONUNBUFFERED=1
# Cache on a compute node. Subsequent steps use only local weights.
"$PY" scripts/cache_weights.py --pool controlled_diversity
export HF_HUB_OFFLINE=1
run=("$PY" scripts/run_controlled_diversity.py --device cuda --batch-size "${BATCH_SIZE:-8}")
if [[ ! -f results/controlled_diversity/clean_preds.npz ]]; then
    "${run[@]}" --clean-only
fi
"${run[@]}"
"$PY" scripts/analyze_controlled_diversity.py --plot
