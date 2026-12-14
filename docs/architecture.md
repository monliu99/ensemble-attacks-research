# Direction B • Ensemble composition and size

The main comparison holds ensemble size at three and varies its members (Table 3). **Ablation B1** removes one or two members from each triple and averages all subsets of each size (Table 4 and Figure 5). Both analyses share the same 23 unique attacks. [Ablation B2](controlled_diversity.md) uses a separate pool.

Use `scripts/run_architecture.py` to select the planned masks. Running `--game all` directly on the architecture pool would evaluate many extra subsets.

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

## Reproduce the comparisons

From the repository root with the [project environment](../README.md#setup) active, list the design and recompute the summary from saved predictions. Listing reads no images or weights. Analysis writes the CSVs and plot in its input folder. For an isolated copy, use [README Section 1](../README.md#reproducing-the-report).

```bash
python scripts/run_architecture.py --list
python scripts/analyze_architecture.py --results results/architecture --plot
```

For a full fresh run, follow [README Section 3](../README.md#reproducing-the-report) or the [Bouchet guide](bouchet.md) with `POOL=architecture`. The wrapper fixes the pool and masks and passes other runner options through. It loads only the current coalition's surrogates and keeps the six targets resident.

An optional short GPU pilot uses the first 20 images by sorted ID. After fetching the dataset and caching the architecture weights, use a separate folder so these files stay out of the full analysis.

```bash
pilot="$PWD/results_rerun/architecture-pilot"
python scripts/run_architecture.py --out "$pilot" --device cuda --n-images 20 --clean-only --batch-size 4
python scripts/run_architecture.py --out "$pilot" --device cuda --n-images 20 --batch-size 4
python scripts/analyze_architecture.py --results "$pilot" --plot
```

For parallel execution where the scheduler permits it, run the clean step once. Assign disjoint chunks with `--chunk I --n-chunks K`, using the same K and one index from 0 to K−1 per worker. Wait for all chunks before analysis. The single-job instructions for Bouchet avoid the course array limit.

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
