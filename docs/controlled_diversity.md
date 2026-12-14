# Direction B • Ablation B2 on architectural diversity

The controlled comparison supplies Tables 5 and 10. Table 6 uses these triples and the singleton runs from [the architecture experiment](architecture.md). Table 13 checks sensitivity to the weighting scheme. See the [report guide](reproduction.md) for the exact rows and calculations.

For each target, hold one surrogate from its family fixed (the anchor). Compare
adding two models from the same other family with adding one from each other
family. Every triple contains exactly one target-family model. This compares
two versus three represented families at fixed size and equal average model
representation. It cannot establish the mechanism behind a difference or
generalize to models outside this pool.

| Target family and targets | Anchors, evaluated separately | Other families | Two-family triples per anchor | Three-family triples per anchor |
|---|---|---|---:|---:|
| CNN (ResNet-152, EfficientNet-B0, ConvNeXt-T) | ResNet-50, VGG-16, DenseNet-121 | Transformer, MLP | 2 | 4 |
| Transformer (PiT-S, BEiT-B) | ViT-B/16, DeiT-S | CNN, MLP | 4 | 6 |
| MLP (ResMLP-S12) | Mixer-B/16, gMLP-S/16 | CNN, Transformer | 4 | 6 |

The model candidates for each family are the anchors in its row. Every mixed
triple appears in all three comparisons. The runner evaluates each triple once
on all six targets. There are 22 two-family and 12 three-family triples, or 34
runs. The main experiment uses fresh predictions throughout, including for
overlaps with earlier experiments. Masks are specific to this pool.

## Plan and fresh runs

With the [project environment](../README.md#setup) active, run `python scripts/run_controlled_diversity.py --list` from the repository root to print the full plan without loading weights or images.

To run all 34 triples, follow [README Section 3](../README.md#reproducing-the-report) or the [Bouchet guide](bouchet.md) with `POOL=controlled_diversity`. The runner needs clean predictions from its own pool. Keep its output separate from the architecture and full pools. Repeating an interrupted attack command skips completed masks.

## Analysis

Use the supplied predictions with the commands below. The first refreshes the CSVs and plot in the specified pool folder. The second prints the exploratory comparisons and adjusted intervals and expects the **parent** directory containing both Direction B pools. For an isolated copy, follow [README Section 1](../README.md#reproducing-the-report).

```bash
python scripts/analyze_controlled_diversity.py --results results/controlled_diversity --plot
python scripts/report_diversity.py --results results
```

For fresh predictions, replace `results` with `results_rerun` in both paths. The exploratory check requires matching image IDs, labels and clean target predictions across the two pools.

The analysis uses only clean-correct images for each target. For a given
anchor, average all pairs from each remaining family separately, then average
those two means with equal weights. For example, with an MLP anchor, the
three CNN pairs each get weight 1/6 and the single Transformer pair gets 1/2.
For the three-family condition, all six CNN–Transformer pairs get weight 1/6
each. This gives each model equal representation across conditions even with
unequal family sizes.

The selected pool directory contains the following files.

- `clean_preds.npz` and `coalitions/*.npz` for the shared prediction format.
- `diversity_ensembles.csv` for the component rates and weights per target and anchor.
- `diversity_summary.csv` for each anchor and the equal-anchor average per target.
  Rates and differences are fractions. Multiply by 100 for percentages and
  percentage points. Positive gain favors three families.
- `diversity.png` for the six target-level gains and paired 95% intervals.

The code averages over anchors on each image before resampling images 2,000
times (seed 0). Intervals describe image uncertainty for these models, with
no adjustment for multiple comparisons. The shared runner uses the original
10 steps, 16/255 budget, momentum 1, and equal logit weights.

## Read-only MLP pilot

```bash
python scripts/analyze_controlled_diversity.py --existing-mlp
```

This prints the original six-triple comparison from the committed full-pool
predictions for ResMLP-S12. It fixes Mixer-B/16 and uses all six pairs among
ResNet-50, VGG-16, ViT-B/16 and DeiT-S. This exploratory subset excludes
DenseNet-121 and gMLP-S/16. It writes nothing and is separate from the main
experiment.
