# Running on Bouchet

Everything is built and tested on a laptop first. Bouchet runs only two things: a ~10-minute
**timing test** (issue #8) and later **one job array** with all coalitions (issue #2).
Connect through OnDemand (cpsc4710.ycrc.yale.edu, YaleSecure or VPN) and open a shell.

## 1. One-time setup (login node, ~15 min, mostly downloads)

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
$PY scripts/cache_weights.py --pool full   # downloads 14 models (~2.5 GB)
HF_HUB_OFFLINE=1 $PY scripts/cache_weights.py --pool full   # must also say "ok" 14 times: proves offline loading works
$PY -m pytest -m "not slow" -q             # ~10 s on CPU; expect all passed
```

**Account and limits** (send this output to Claude; it decides how many array tasks to use):

```bash
sacctmgr -nP show assoc user=$USER format=account,partition,qos,maxjobs,maxsubmit,maxwall,grptres
sinfo -p education_gpu -o "%P %l %G %D %t"
```

## 2. Timing test (~10 min on one GPU)

```bash
source scripts/env.sh
mkdir -p logs
sbatch --account=<ACCOUNT> --export=ALL,PY=$PY slurm/timing.sbatch   # <ACCOUNT> from the sacctmgr output
squeue -u $USER                     # wait until it disappears
cat logs/timing-*.out               # clean accuracies, then the GPU-hour estimate
```

If the log shows `CUDA out of memory`, resubmit with a smaller batch:
`sbatch --account=<ACCOUNT> --export=ALL,PY=$PY,BATCH_SIZE=16 slurm/timing.sbatch`.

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

`clean_preds.npz` doubles as the pre-step for the big run, so the job array can start right after.
