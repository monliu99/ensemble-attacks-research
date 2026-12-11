#!/bin/bash
#SBATCH --job-name=architecture
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/architecture-%A-%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export HF_HUB_OFFLINE=1
"${PY:?Set PY to the project Python}" scripts/run_architecture.py \
  --device cuda --batch-size "${BATCH_SIZE:-8}" \
  --chunk "$SLURM_ARRAY_TASK_ID" --n-chunks 4
