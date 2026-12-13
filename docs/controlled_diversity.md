# Controlled architectural diversity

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

## Bouchet

From the repository root, use the existing project environment and 1,000-image
dataset (see [setup](bouchet.md)). Set PY to the absolute path to the venv's
Python. With that venv activated, run the following.

```bash
export PY="$(command -v python)"
source scripts/env.sh
"$PY" scripts/run_controlled_diversity.py --list
mkdir -p logs
sbatch --export=ALL,PY="$PY" slurm/controlled_diversity.sbatch
```

The list command only prints configurations. The single GPU job uses account
`cpsc4710`, caches the pretrained models on the compute node, writes the clean
predictions once, runs the 34 triples, then generates both CSVs and the plot.
Check `squeue -u "$USER"` and `logs/controlled-diversity-<jobid>.out`.
Resubmit after interruption to skip completed runs. If needed, pass
`--export=ALL,PY="$PY",BATCH_SIZE=4` to sbatch to reduce memory use.
Avoid simultaneous jobs in the same directory.

## Analysis

```bash
"$PY" scripts/analyze_controlled_diversity.py --plot
```

The analysis uses only clean-correct images for each target. For a given
anchor, average all pairs from each remaining family separately, then average
those two means with equal weights. For example, with an MLP anchor, the
three CNN pairs each get weight 1/6 and the single Transformer pair gets 1/2.
For the three-family condition, all six CNN–Transformer pairs get weight 1/6
each. This gives each model equal representation across conditions even with
unequal family sizes.

Under `results/controlled_diversity/` the runner and analysis produce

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
"$PY" scripts/analyze_controlled_diversity.py --existing-mlp
```

This prints the original six-triple comparison from the committed full-pool
predictions for ResMLP-S12. It fixes Mixer-B/16 and uses all six pairs among
ResNet-50, VGG-16, ViT-B/16 and DeiT-S. This exploratory subset excludes
DenseNet-121 and gMLP-S/16. It writes nothing and is separate from the main
experiment.
