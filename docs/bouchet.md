# Running on Bouchet

To verify the submitted numbers without using cluster time, use the [CPU instructions](../README.md#reproducing-the-report). This guide covers fresh runs on Yale's Bouchet cluster with the course account `cpsc4710`. Connect through Yale OnDemand or SSH. Run commands from the repository root after cloning.

## 1. Set up the environment

Skip the clone if you already have a checkout. Use a project directory visible to both login and compute nodes.

```bash
cd "$HOME/project_cpsc4710/$USER"
git clone https://github.com/monliu99/ensemble-attacks-research.git
cd ensemble-attacks-research
```

If the repository already has a working CUDA `.venv`, skip installation. Otherwise use `uv` with the CUDA 12.8 wheels used for the project. If using Python 3.12 with pip instead, follow [Setup](../README.md#setup) and enable the GPU installation line.

```bash
unset PYTHONPATH
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch==2.11.0 torchvision \
    --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt
```

**In each new login shell**, return to the repository root and run this block. Setting `PY` explicitly avoids relying on a system `python` command. The environment script redirects the weight caches to the project directory.

```bash
source .venv/bin/activate
export PY="$PWD/.venv/bin/python"
source scripts/env.sh
export R="$PWD/results_rerun"
mkdir -p logs "$R"
"$PY" -c "import sys, torch, timm; print(sys.executable, torch.__version__, timm.__version__, torch.version.cuda)"
```

The original jobs used torch 2.11.0+cu128 with timm 1.0.32 for Direction A and 1.0.31 for both Direction B pools. For the same timm versions, use `uv pip install --python "$PY" timm==1.0.32` before caching Direction A and `uv pip install --python "$PY" timm==1.0.31` before caching Direction B. Wait for every job using that environment to finish before changing it. The login shell can report no visible GPU even when the CUDA build is installed.

## 2. Prepare data and models

```bash
bash scripts/fetch_data.sh
"$PY" scripts/run_architecture.py --list
"$PY" scripts/run_controlled_diversity.py --list
```

Expect 1,000 images and 1,000 class names. The lists print the 23 unique architecture runs and 34 controlled triples without loading weights. Download weights for the desired pool on a compute node with internet access. Loading VGG-16 can exceed the login node's memory allowance.

```bash
export POOL=full
# For other jobs set POOL=architecture or POOL=controlled_diversity instead.
srun --account=cpsc4710 --partition=education --cpus-per-task=2 --mem=8G \
    --time=00:30:00 "$PY" scripts/cache_weights.py --pool "$POOL"
```

Repeat the cache step when switching pools. The GPU job below uses `HF_HUB_OFFLINE=1`, so resolve any missing downloads before submitting it.

## 3. Submit one pool at a time

The original course allocation limited users to one submitted GPU job. Use the [recorded limits](../results/bouchet_limits.txt) as historical context. To check current availability use `sinfo -p education_gpu -o "%P %l %G %D %t"`.

| `POOL` | Output under `$R` | Expected coalition files | Requested time |
|---|---|---:|---|
| `full` | `coalitions/` | 271 | 24 h |
| `architecture` | `architecture/coalitions/` | 23 | 8 h |
| `controlled_diversity` | `controlled_diversity/coalitions/` | 34 | 6 h |

Use the same `POOL` as in the cache step. The block submits a single job, prepares any missing clean predictions and then runs that pool. It creates fresh results under `results_rerun/` on first use. To resume, use that same folder and the same software and data. To start over, choose a new empty `R` outside `results/`.

```bash
case "$POOL" in
    full) LIMIT=1-00:00:00 ;;
    architecture) LIMIT=08:00:00 ;;
    controlled_diversity) LIMIT=06:00:00 ;;
    *) echo "Select a pool from the table above" >&2; LIMIT= ;;
esac

JOB=$(sbatch --parsable --account=cpsc4710 --partition=education_gpu \
    --gres=gpu:1 --cpus-per-task=4 --mem=24G --time="${LIMIT:?Select a valid POOL}" \
    --job-name="$POOL" --output="logs/$POOL-%j.out" --export=ALL <<'JOBSCRIPT'
#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${PY:?Set PY}" "${R:?Set R}" "${POOL:?Set POOL}"
source scripts/env.sh
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
"$PY" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'"
if [[ "$POOL" == full ]]; then
    if [[ ! -f "$R/timing.ok" || ! -f "$R/timing.json" || ! -f "$R/clean_preds.npz" ]]; then
        "$PY" scripts/timing.py --pool full --device cuda --batch-size "${TIMING_BATCH:-32}" --out "$R"
        touch "$R/timing.ok"
    fi
    "$PY" scripts/run_coalitions.py --pool full --game all --device cuda \
        --batch-size "${BATCH_SIZE:-16}" --out "$R"
else
    case "$POOL" in
        architecture) runner=scripts/run_architecture.py ;;
        controlled_diversity) runner=scripts/run_controlled_diversity.py ;;
        *) exit 2 ;;
    esac
    run=("$PY" "$runner" --device cuda --batch-size "${BATCH_SIZE:-8}" --out "$R/$POOL")
    if [[ ! -f "$R/$POOL/clean_preds.npz" ]]; then
        "${run[@]}" --clean-only
    fi
    "${run[@]}"
fi
JOBSCRIPT
)
echo "Job $JOB"
```

The original files in `slurm/` use the default `results/` paths. In a checkout containing the paper's results those jobs can skip finished masks or replace clean predictions. The original `architecture.sbatch` also requests a four-task array. The submission above avoids both issues and leaves the supplied files intact.

## 4. Monitor and resume

```bash
squeue -u "$USER"
tail -n 30 "logs/$POOL-$JOB.out"
sacct -j "$JOB" --format=JobID,State,ExitCode,Elapsed,MaxRSS
for folder in "$R" "$R/architecture" "$R/controlled_diversity"; do
    if [[ -d "$folder/coalitions" ]]; then
        echo "$folder"
        find "$folder/coalitions" -maxdepth 1 -name '*.npz' | wc -l
    fi
done
```

After reconnecting, repeat the shell setup, then restore `POOL` and `JOB` using the job name and ID in `logs/`. A job leaving the queue can mean success or failure. Check for `COMPLETED`, exit code `0:0`, the expected file count and successful analysis. The timing step writes `$R/timing.json` and `$R/clean_preds.npz` before the first full-pool coalition. This submission block creates `timing.ok` only after the gradient checks pass.

- For timeout or node failure, resubmit the same pool and output directory. Completed masks are skipped. Do not submit two writers for the same pool.
- For GPU memory errors, set `export BATCH_SIZE=4` or, if the timing step failed, `export TIMING_BATCH=8` before resubmitting. Use `unset BATCH_SIZE TIMING_BATCH` to restore the defaults for the next pool.
- For missing weights, check `PY`, `HF_HOME` and `TORCH_HOME`, then repeat the online cache step for the selected pool.
- If the scheduler rejects a second job, wait for the first to finish. A successful submission prints a numeric job ID.

## 5. Analyze the new predictions

After all three jobs complete, use the **second code block of [README Section 1](../README.md#reproducing-the-report)** with `R="$PWD/results_rerun"` and the venv active. Run CPU analysis on a CPU allocation or copy the full rerun directory to a laptop with the repository and dependencies. Keep the same directory layout. For partial runs, run only the relevant analysis commands. See [the report guide](reproduction.md) for cross-pool comparisons, runtimes, figures and the LaTeX build.
