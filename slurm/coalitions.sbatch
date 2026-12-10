#!/bin/bash
# All 255 main coalitions + 16 useless-model coalitions in ONE job on one GPU.
# Submit from the repo root after the timing test (it wrote results/clean_preds.npz):
#   mkdir -p logs && sbatch --account=cpsc4710 --export=ALL,PY=$PY slurm/coalitions.sbatch
#
# Why one job: the education_gpu QOS (part_education_gpu) allows 1 submitted job and 1 GPU per
# user, max 1 day (job arrays are rejected with QOSMaxSubmitJobPerUserLimit).
# Sizing (results/timing.json, RTX A5000, the slowest GPU there): ~12.2 GPU-h at batch 32,
# so 24 h leaves room for batch 16. Batch 16, not 32: batch 32 peaked at 21,844 MiB on the 24 GB
# A5000. Batch size does not change results (per-image loss and normalization).
#
# Resumable: finished coalitions are skipped, so after a timeout or crash just resubmit.
# Optional split across two accounts (e.g., a teammate runs half): CHUNK=0 or 1 with N_CHUNKS=2
# in --export; each half then needs its own results pushed.
#SBATCH --job-name=ens-coalitions
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/coalitions-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export HF_HUB_OFFLINE=1   # weights come from hf_cache/ (downloaded on a compute node, see docs/bouchet.md)

CHUNK=${CHUNK:-0}
N_CHUNKS=${N_CHUNKS:-1}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# fail in seconds, not after hours on CPU, if PY is unset (env.sh falls back to "python") or has no CUDA
"$PY" -c "import torch, timm; assert torch.cuda.is_available(), 'this Python cannot see the GPU: check PY (docs/bouchet.md)'"
"$PY" scripts/run_coalitions.py --pool full --game all --device cuda \
  --chunk "$CHUNK" --n-chunks "$N_CHUNKS" --batch-size "${BATCH_SIZE:-16}"
