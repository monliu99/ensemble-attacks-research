#!/bin/bash
# All 255 main coalitions + 16 useless-model coalitions, split into 12 array tasks.
# Submit from the repo root after the timing test (it wrote results/clean_preds.npz):
#   mkdir -p logs && sbatch --account=cpsc4710 --export=ALL,PY=$PY slurm/coalitions.sbatch
#
# Sizing (results/timing.json, RTX A5000): ~12.2 GPU-h in total, so ~1 GPU-h per task.
# %6 keeps at most 6 GPUs busy at once on the shared class partition (~2 h wall clock if free).
# Batch 16, not the timing test's 32: batch 32 peaked at 21.8 GB on a 24 GB A5000, the smallest
# GPU in education_gpu. Batch size does not change results (per-image loss and normalization).
#
# Resumable: finished coalitions are skipped, so after a timeout or crash just resubmit the
# whole array. N_CHUNKS is fixed here (not SLURM_ARRAY_TASK_COUNT) so a partial resubmit
# such as --array=3 still runs chunk 3 of 12.
#SBATCH --job-name=ens-coalitions
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-11%6
#SBATCH --output=logs/coalitions-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export HF_HUB_OFFLINE=1   # weights come from hf_cache/ (downloaded on a compute node, see docs/bouchet.md)

N_CHUNKS=12
if [ "$SLURM_ARRAY_TASK_ID" -ge "$N_CHUNKS" ]; then
  echo "array index $SLURM_ARRAY_TASK_ID is outside 0-$((N_CHUNKS - 1))" >&2
  exit 1
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# fail in seconds, not after 3 h on CPU, if PY is unset (env.sh falls back to "python") or has no CUDA
"$PY" -c "import torch, timm; assert torch.cuda.is_available(), 'this Python cannot see the GPU: check PY (docs/bouchet.md)'"
"$PY" scripts/run_coalitions.py --pool full --game all --device cuda \
  --chunk "$SLURM_ARRAY_TASK_ID" --n-chunks "$N_CHUNKS" --batch-size "${BATCH_SIZE:-16}"
