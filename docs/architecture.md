# Architectural diversity experiments

This setup reuses the shared MI-FGSM implementation, wrappers, clean-correct
fooling rate, coalition runner, and atomic result format. The original `full`
and `tiny` pools are unchanged. Experiment outputs go to `results/architecture/`.
Do not run the unrestricted `--game all` with the architecture pool: only the fixed
plan is needed, not all 2^11 subsets.

## Design

`ensattack/architecture.py` defines four candidate groups:

| Group | Candidates |
|---|---|
| related_resnet | ResNet-18, ResNet-34, ResNet-50 |
| related_deep_resnet | ResNet-34, ResNet-50, ResNet-101 |
| different_cnn | ResNet-50, VGG-16, DenseNet-121 |
| cross_family | ResNet-50, ViT-B/16, MLP-Mixer-B/16 |

Every nonempty subset of each three-model group is evaluated, sharing duplicate
attacks. This gives three singletons, three pairs, and one triple per group.
Compare compositions at the same size; the size curves average all subsets of
each fixed candidate group, avoiding a hand-picked insertion order. All six
original targets remain held out, including ResNet-152. Defaults remain
10 steps, epsilon 16/255, momentum 1, and equal-weight fused logits.

These are controlled settings, not a causal isolation of diversity: models differ
in training and standalone strength. The summary reports mean singleton transfer
and paired gains over it; inspect those alongside composition contrasts. The
second ResNet group is a depth sensitivity check. Cross-family coverage here is
one specific CNN/ViT/MLP composition; conclusions should reflect that scope.

## Run

Use the environment and data setup in `docs/bouchet.md`, then:

```bash
source scripts/env.sh
$PY scripts/run_architecture.py --list
$PY scripts/cache_weights.py --pool architecture
HF_HUB_OFFLINE=1 $PY scripts/cache_weights.py --pool architecture
$PY scripts/run_architecture.py --clean-only
$PY scripts/run_architecture.py --batch-size 8
$PY scripts/analyze_architecture.py --plot
```

For a quick pilot, use a separate directory:

```bash
$PY scripts/run_architecture.py --out results/architecture-pilot --n-images 20 --clean-only
$PY scripts/run_architecture.py --out results/architecture-pilot --n-images 20 --batch-size 4
$PY scripts/analyze_architecture.py --results results/architecture-pilot --plot
```

The wrapper fixes pool and masks; other shared runner options are
forwarded. A repeated command resumes completed coalitions. Surrogates load per
coalition to reduce memory; the six targets remain resident. Reduce batch size
if necessary. The wrapper rejects the shared `results/` directory and directories
containing another pool's clean predictions.

For parallel cluster execution, run the clean step once, then assign disjoint
chunks with `--chunk I --n-chunks K`, using the same K for every worker. An
example array script is `slurm/architecture.sbatch`. Cache weights and clean
predictions before submitting it. Do not launch competing workers for the same
chunk.

## Outputs

- `architecture_summary.csv`: per target/group/size mean fooling rate, 95%
  image-bootstrap interval, mean constituent standalone transfer, and paired
  gain interval. Singletons provide the non-ensemble baseline.
- `architecture_contrasts.csv`: matched-size differences (A minus B) with paired
  95% intervals. Positive values favor A.
- `architecture.png` with `--plot`: per-target ensemble-size curves.

The bootstrap resamples each target's clean-correct images and uses identical
draws across ensembles and baselines. Intervals condition on the selected models
and clean-correct subset; they do not quantify variability over model choices.
They are unadjusted exploratory intervals across multiple comparisons.
Analysis requires all planned results and rejects mixed attack settings.

The first eight surrogate bits match the `full` pool, but its result files carry
different pool metadata. Use the architecture pool's own outputs for analysis.
