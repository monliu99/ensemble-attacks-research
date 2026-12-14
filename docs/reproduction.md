# Reproducing the report

Start with [README Section 1](../README.md#reproducing-the-report). The commands below assume Bash, an active project environment and the repository root as the working directory. Keep `R` from that section to check newly computed outputs. To inspect the supplied files directly, use `R="$PWD/results"`. For a complete fresh GPU rerun, use `R="$PWD/results_rerun"`.

## Where each result comes from

Paths below are relative to `$R` unless they start with `scripts/`, `report/` or `ensattack/`. Use unrounded values for differences and means. Multiply rates by 100 only for tables that report percentages. A difference between percentages is in percentage points.

| Paper | How to reproduce it |
|---|---|
| Table 1 | `timing.json` → `clean_accuracy`, grouped by `POOLS["full"]` in `ensattack/models.py`. The random model uses seed 0. |
| Table 2 | `analysis/shapley_ci.csv` supplies the sum of `phi` and the maximum `alone` per target. `rank_correlation.csv` gives within-target and pooled ranks, `stress_rho.csv` gives `rho_vs_full` and `null_model_ci.csv` gives the random model's credit. All four CSVs are in `analysis/`. |
| Table 3 | In `architecture/architecture_summary.csv` select `size=3`. For the final column, select `size=3`, `group_a=cross_family`, `group_b=different_cnn` in `architecture/architecture_contrasts.csv`. Use `difference`, `ci_low` and `ci_high`. |
| Table 4 · B1 | In `architecture/architecture_summary.csv` use `fooling_rate` for each target, group and size. The first two sizes average all singletons and all pairs respectively. |
| Table 5 · B2 | In `controlled_diversity/diversity_summary.csv` select `anchor=overall`. Read `two_family_fr`, `three_family_fr`, `gain`, `ci_low` and `ci_high`. Positive gain favors three families. |
| Table 6 | `python scripts/report_diversity.py --results "$R"` prints the top panel as `replace CNN pair` and the bottom panel as `mixer_b16` or `vit_b16`. Output columns are already in percent or points. The CNN baseline averages ResNet-50, VGG-16 and DenseNet-121, paired or individually. |
| Table 7 | In `analysis/shapley_ci.csv` each cell is `phi` with `alone` in parentheses. Sum `phi` down each target column. |
| Table 8 | `python scripts/run_architecture.py --list` prints the [four candidate groups](architecture.md) and their subsets. Use the `k=3` rows. Shared subsets have the same mask. |
| Table 9 | Use the singleton predictions in `architecture/coalitions/`. The first example below prints all eight rows. |
| Table 10 | Use the same CSV as Table 5, selecting the individual anchors instead of `overall`. |
| Tables 11–13 | See the checks below for rank changes, interactions, agreement across runs, error overlap and weighting. |
| Figures 1–3 | `scripts/make_figures.py` reads `analysis/` and produces `figures/fig_shapley.pdf`, `fig_interactions.pdf` and `fig_phi_vs_alone.pdf`, plus PNG copies. Figure 2 averages interactions over targets. |
| Figure 4 | The two dataset PDFs are supplied with the proposal. See [Dataset figures](#dataset-figures) to recreate them from images. |
| Figure 5 · B1 | `scripts/analyze_architecture.py --plot` writes `architecture/architecture.png`. The separate `controlled_diversity/diversity.png` visualizes Table 5. |

The target names ResMLP-12 and ResMLP-S12 both refer to `resmlp_s12`. The model identifiers, pretrained weight names and input normalization are in [models.py](../ensattack/models.py).

### Sampling and controls

- All pools use the same held-out targets and attack settings. Only images that a given target classified correctly before the attack count toward its fooling rate. The experiments use equal weights on model logits.
- Direction A resamples the entire image list and recomputes the rates on each draw. The held-out-family test restricts the full game to the remaining surrogates. Adding the random network to the four partners in `POOLS["full"].null_partners` requires 16 extra runs.
- Direction B resamples each target's initially correct images. B1 averages subsets of the same size. B2 averages paired differences over fixed surrogates on each image before resampling. The [balancing weights](controlled_diversity.md#analysis) apply only during analysis.
- Paired draws use seed 0. The usual 95% intervals use 2,000 resamples. Table 6 uses 20,000 resamples with unadjusted 95% intervals. Table 13 uses 50,000 resamples and tail probabilities of `0.05 / (2 * 6)` on each side for the six-target Bonferroni check. Table 5 retains its unadjusted intervals.

## Checking the appendix

These examples read existing files and print values. They accept the same `R` as the analysis commands. They do not load pretrained models.

### Table 9 and Table 12

Table 9 uses Direction B's architecture pool. Table 12 uses Direction A's full pool. The two runs can differ slightly even for the same surrogate. For Table 12, compare each attack to DeiT-S alone on exactly the same initially correct images.

```bash
python - "$R" <<'PY'
from pathlib import Path
import sys
from ensattack.results import load_npz, load_runs

root = Path(sys.argv[1])
base = root / "architecture"
meta, clean = load_npz(base / "clean_preds.npz")
ok = clean["target_preds"] == clean["labels"]
print("Table 9 (%)", *meta["targets"])
for mask, pred in sorted(load_runs(base).items()):
    if mask.bit_count() == 1:
        name = meta["surrogates"][mask.bit_length() - 1]
        rates = ((pred != clean["labels"]) & ok).sum(axis=1) / ok.sum(axis=1)
        print(name, *[f"{100*r:.1f}" for r in rates])

meta, clean = load_npz(root / "clean_preds.npz")
runs = load_runs(root)
t = meta["targets"].index("resmlp_s12")
ok = clean["target_preds"][t] == clean["labels"]
deit, mixer = [1 << meta["surrogates"].index(n) for n in ("deit_s", "mixer_b16")]
def errors(mask):
    return runs[mask][t, ok] != clean["labels"][ok]

ref = errors(deit)
print("Table 12, DeiT-S errors", ref.sum())
print("mask / errors / shared / new / recovered / net change")
for mask in (mixer, deit | mixer):
    e = errors(mask)
    print(mask, e.sum(), (ref & e).sum(), (~ref & e).sum(),
          (ref & ~e).sum(), e.sum() - ref.sum())
PY
```

The supplied pair has 26 new errors and 23 recoveries, a net increase of 3. This compares attacks in isolation. The Shapley interaction also averages over other coalition members.

### Table 11 and runtime

Use the target rows in `analysis/interactions_ci.csv`. Exclude the additional `mean` rows to avoid counting each pair twice across summaries. The consistency script joins pools by member names and computes Direction B minus Direction A. Table 11 uses absolute gaps.

```bash
python - "$R" <<'PY'
from pathlib import Path
import sys
import pandas as pd
from ensattack.results import load_npz

root = Path(sys.argv[1])
def read(name):
    return pd.read_csv(root / "analysis" / (name + ".csv"))

s = read("shapley_ci")
pairs = read("interactions_ci").query("target != 'mean'")
null = read("null_model_ci").set_index("target")
gap = read("consistency")
summary = pd.DataFrame({
    "changed": (s.rank_alone != s.rank_phi).groupby(s.target).sum(),
    "share_pct": 100 * s.groupby("target").share_of_full.max(),
    "negative": (pairs.I < 0).groupby(pairs.target).sum(),
    "below_zero": (pairs.hi < 0).groupby(pairs.target).sum(),
    "random_pct": 100 * null.alone_null,
})
gaps = 100 * gap.fr_diff.abs().groupby(gap.target).agg(["mean", "max"])
print(summary.join(gaps).round(1).to_string())
print("Totals", summary[["changed", "negative", "below_zero"]].sum().to_dict())
for name in (".", "architecture", "controlled_diversity"):
    paths = list((root / name / "coalitions").glob("*.npz"))
    seconds = sum(load_npz(p)[0]["seconds"] for p in paths)
    print(name, len(paths), "runs", round(seconds / 3600, 2), "GPU hours")
PY
```

The saved runs give 7 changed ranks, 168 negative interactions and 167 intervals below zero. For the last row use the maximum credit share, range of random standalone rates, and mean and maximum absolute gap across all shared runs and targets. The recorded seconds exclude queue time and setup. The timing estimate and peak memory are separate measurements in `timing.json`.

### Table 13

For the unweighted baseline, count every two-family triple equally within each fixed surrogate. For the balanced baseline use the overall rows of Table 5. Average the fixed surrogates equally within a target and average the six targets equally for the final row. Compute gains before rounding.

```bash
python - "$R" <<'PY'
from pathlib import Path
import sys
import pandas as pd

base = Path(sys.argv[1]) / "controlled_diversity"
rows = pd.read_csv(base / "diversity_ensembles.csv")
overall = pd.read_csv(base / "diversity_summary.csv").query("anchor == 'overall'")
table = overall.set_index("target")[["two_family_fr", "three_family_fr"]].copy()
two = rows.loc[rows.families == "two"]
unweighted = two.groupby(["target", "anchor"]).fooling_rate.mean().groupby("target").mean()
table.insert(0, "unweighted", unweighted)
table["raw_gain"] = table.three_family_fr - table.unweighted
table["balanced_gain"] = table.three_family_fr - table.two_family_fr
table.loc["Mean"] = table.mean()
print((100 * table).round(2).to_string())
PY
python scripts/report_diversity.py --results "$R"
```

Use the last two entries of each `diversity (Bonferroni)` line for the adjusted interval. For BEiT-B the unweighted and balanced gains round to +3.67 and +0.70 points respectively. The script reads both Direction B pools and checks that the image IDs, labels and clean target predictions agree.

## Dataset figures

Only this step needs the original images to rebuild the plots. From the repository root, write the new plots and dataset summary to a separate directory.

```bash
bash scripts/fetch_data.sh
EDA="$(mktemp -d)"
python -I 20261021_project-proposal/proposal/eda/eda.py \
    data/targeted-transfer/dataset data/imagenet_classes.txt "$EDA" "$EDA/dataset_stats.md"
```

The supplied [dataset statistics](../20261021_project-proposal/proposal/eda/dataset_stats.md) give the reference values. To use these new plots in the report copy below, copy `"$EDA"/eda_*.pdf` into `"$P/figures/"` after `make_tables.py` and before compiling.

## Building a separate report copy

The supplied report can compile as-is. For a separate build with regenerated Tables 1, 2 and 7 and refreshed plots, run the following after the analysis steps. `make_tables.py` always copies figures from the repository's default directories, even with a custom `--results`. The explicit copies select the plots generated from `$R`.

```bash
P="$(mktemp -d)/report"
cp -R report "$P"
python scripts/make_tables.py --results "$R" --report "$P"
cp "$R"/figures/fig_*.pdf "$P/figures/"
cp "$R/architecture/architecture.png" "$P/figures/"
echo "Report copy is $P"
```

Tables 3–6 and 8–13 are supplied as LaTeX. For a fresh experiment with different values, update the numerical claims in `$P/main.tex` and the relevant sources below. The generator also assumes the original design and bootstrap settings in its captions. Recompiling by itself preserves hand-entered values.

| Tables | Source in the report copy |
|---|---|
| 3 and 4 | `tables/tab_architecture.tex` and `tables/tab_architecture_size.tex` |
| 5 and 6 | `tables/tab_controlled.tex` and `tables/tab_family_contrasts.tex` |
| 8 | `main.tex`, Appendix D |
| 9 and 10 | `tables/tab_architecture_single.tex` and `tables/tab_anchors.tex` |
| 11–13 | `tables/tab_checks.tex` |

```bash
(cd "$P" && pdflatex -halt-on-error main.tex && bibtex main && \
    pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

The output is `$P/main.pdf`. Check the last LaTeX pass for unresolved references and compare against the [supplied report](../report/main.pdf).
