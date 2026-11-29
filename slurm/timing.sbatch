#!/bin/bash
# Feasibility test: clean accuracy of all 15 models + timed full 8-model coalition.
# Submit from the repo root (see docs/bouchet.md):
#   mkdir -p logs && sbatch --account=<ACCOUNT> --export=ALL,PY=$PY slurm/timing.sbatch
#SBATCH --job-name=ens-timing
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/timing-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export HF_HUB_OFFLINE=1   # compute nodes may have no internet; weights come from hf_cache/

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PY" -c "import torch, timm; print('torch', torch.__version__, 'timm', timm.__version__); assert torch.cuda.is_available(), 'this Python cannot see the GPU: check PY (docs/bouchet.md)'"
"$PY" scripts/timing.py --pool full --batch-size "${BATCH_SIZE:-32}"
