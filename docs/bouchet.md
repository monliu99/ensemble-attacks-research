# Running on Bouchet

Everything is built and tested on a laptop first. Bouchet runs only two things: a ~10-minute
**timing test** (issue #8) and later **one GPU job** with all 271 coalitions (issues #2 and #9).
Connect through OnDemand (cpsc4710.ycrc.yale.edu, YaleSecure or VPN) and open a shell.

## 1. One-time setup (~15 min, mostly downloads; the weight download runs on a compute node)

```bash
cd ~/project_cpsc4710/$USER
git clone git@github.com:monliu99/ensemble-attacks-research.git
cd ensemble-attacks-research
git config user.email "259955630+monliu99@users.noreply.github.com"   # GitHub rejects pushes with a private email
```

**Python.** First try the shared course environment:

```bash
/nfs/roberts/project/cpsc4710/shared/.venv/bin/python -c "import torch, timm; print(torch.__version__, timm.__version__, torch.version.cuda)"
```

If that prints versions (CUDA 12.x), use it: `export PY=/nfs/roberts/project/cpsc4710/shared/.venv/bin/python`.
If it fails (e.g., no timm), make a project venv with uv, as in HW2. Plain `pip install torch` gets a CUDA 13 build
that cannot use these GPUs, so torch must come from the cu128 index:

```bash
uv venv ~/project_cpsc4710/$USER/venvs/project --python 3.12
export PY=~/project_cpsc4710/$USER/venvs/project/bin/python
uv pip install --python $PY torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $PY timm numpy scipy pillow matplotlib pytest
```

**Data, weights, quick check:**

```bash
source scripts/env.sh                      # sets HF_HOME/TORCH_HOME to folders inside the repo
bash scripts/fetch_data.sh                 # expect: images: 1000, class names: 1000
# downloads 14 models (~2.5 GB); must run on a compute node: the login node's memory cap
# kills the process ("Killed") while loading VGG-16. Compute nodes do have internet.
srun --account=cpsc4710 --partition=education -c 2 --mem=8G -t 30 $PY scripts/cache_weights.py --pool full
$PY -m pytest -m "not slow" -q             # ~10 s on CPU; expect all passed
```

There is no separate offline check: the timing job loads every model with `HF_HUB_OFFLINE=1`
first thing, so a missing download fails it within a minute.

**Account and limits** (send this output to Claude; it sizes the full run):

```bash
sacctmgr -nP show assoc user=$USER format=account,partition,qos,maxjobs,maxsubmit,maxwall,grptres
sinfo -p education_gpu -o "%P %l %G %D %t"
```

## 2. Timing test (~10 min on one GPU)

```bash
source scripts/env.sh
mkdir -p logs
sbatch --account=cpsc4710 --export=ALL,PY=$PY slurm/timing.sbatch
squeue -u $USER                     # wait until it disappears
cat logs/timing-*.out               # clean accuracies, then the GPU-hour estimate
```

If the log shows `CUDA out of memory`, resubmit with a smaller batch:
`sbatch --account=cpsc4710 --export=ALL,PY=$PY,BATCH_SIZE=16 slurm/timing.sbatch`.

What to look for: every pretrained model's clean accuracy should be roughly 0.7 to 0.95, and the random
ResNet-50 near 0. A pretrained model near 0 would mean a label or normalization bug, so stop and tell Claude.
The job also checks that every surrogate passes a gradient back to the image; if one doesn't, it ends with
`STOP: ...` (the report is still saved).

## 3. Send the results back

```bash
git add results/timing.json results/clean_preds.npz
git commit -m "Timing test on Bouchet (refs #8)"
git push
```

`clean_preds.npz` doubles as the pre-step for the big run, so the full coalition job can start right after.

## 4. All coalitions (issues #2 and #9)

Measured on 2026-12-09 (RTX A5000): ~12 GPU-h for all 271 coalitions (255 main + 16 with the
useless model). The education_gpu QOS allows only **1 submitted job and 1 GPU per user, max 1 day**
(an array fails with `QOSMaxSubmitJobPerUserLimit`), so `slurm/coalitions.sbatch` is one job on one
GPU: ~12-15 h. While it runs you cannot submit anything else to education_gpu.

```bash
export PY=~/project_cpsc4710/$USER/venvs/project/bin/python   # the Python from step 1 (or the shared .venv if that worked); a new shell forgets PY
source scripts/env.sh
mkdir -p logs
JOB=$(sbatch --parsable --account=cpsc4710 --export=ALL,PY=$PY slurm/coalitions.sbatch); echo "job [$JOB]"
squeue -u $USER                                   # wait until the job is gone
ls results/coalitions/*.npz | wc -l               # expect 271
grep -li -E "error|killed|cancelled|oom|traceback|missing" logs/coalitions-${JOB}.out   # expect nothing
```

If fewer than 271 files exist (timeout, out of memory, node failure), resubmit the same `JOB=$(sbatch ...)`
line: finished coalitions are skipped, and the grep then checks only the new job's log. If the log shows
`CUDA out of memory`, add `BATCH_SIZE=8` to `--export`.
Then push the results (only the `.npz` files: a task killed mid-write can leave a `.tmp` behind):

```bash
rm -f results/coalitions/*.tmp
git add results/coalitions/*.npz
git commit -m "All 271 coalition attacks on Bouchet (refs #2, #9)"
git push
```
