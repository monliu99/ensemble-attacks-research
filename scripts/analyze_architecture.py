"""Summarize the architectural diversity runs with paired bootstrap intervals and composition contrasts."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ensattack.architecture import GROUPS, bootstrap_means, experiment_plan
from ensattack.models import POOLS
from ensattack.results import coalition_path, load_npz


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results/architecture")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    pool = POOLS["architecture"]
    plan = experiment_plan(pool)
    meta, clean = load_npz(args.results / "clean_preds.npz")
    targets = [s.name for s in pool.targets]
    if meta["pool"] != "architecture" or meta["targets"] != targets:
        ap.error("clean predictions do not match the architecture pool")
    labels = clean["labels"]
    shape = (len(targets), len(labels))
    if clean["target_preds"].shape != shape:
        ap.error("invalid clean prediction shape")
    masks = sorted({r["mask"] for r in plan})
    runs, settings = {}, None
    for mask in masks:
        path = coalition_path(args.results, mask)
        if not path.exists():
            ap.error(f"missing {path}; finish the fixed experiment plan first")
        run_meta, arrays = load_npz(path)
        expected = {"pool": "architecture", "n_images": len(labels), "targets": targets,
                    "mask": mask, "members": [s.name for s in pool.members(mask)]}
        if any(run_meta.get(k) != v for k, v in expected.items()) or arrays["preds"].shape != shape:
            ap.error(f"incompatible result: {path}")
        current = {k: run_meta[k] for k in ("eps", "steps", "mu")}
        if settings is not None and current != settings:
            ap.error(f"mixed attack settings: {path}")
        settings = current
        runs[mask] = arrays["preds"]
    summaries, contrasts = [], []
    for t, target in enumerate(pool.targets):
        correct = clean["target_preds"][t] == labels
        if not correct.any():
            ap.error(f"no clean-correct images for {target.name}")
        outcomes = np.stack([runs[m][t, correct] != labels[correct] for m in masks])
        index = {m: i for i, m in enumerate(masks)}
        means, samples = bootstrap_means(outcomes, args.n_bootstrap, args.seed)
        group_values = {}
        for group in GROUPS:
            for size in (1, 2, 3):
                rows = [r for r in plan if r["group"] == group and r["size"] == size]
                ix = [index[r["mask"]] for r in rows]
                value, draws = means[ix].mean(), samples[:, ix].mean(axis=1)
                baseline_masks = sorted({1 << i for r in rows for i in range(len(pool.surrogates))
                                         if r["mask"] >> i & 1})
                bx = [index[m] for m in baseline_masks]
                baseline, baseline_draws = means[bx].mean(), samples[:, bx].mean(axis=1)
                lo, hi = np.quantile(draws, [.025, .975])
                dlo, dhi = np.quantile(draws - baseline_draws, [.025, .975])
                summaries.append(dict(target=target.name, target_family=target.family, group=group,
                                      size=size, n_ensembles=len(rows), n_clean_correct=int(correct.sum()),
                                      fooling_rate=value, ci_low=lo, ci_high=hi,
                                      mean_standalone=baseline, gain_over_standalone=value-baseline,
                                      gain_ci_low=dlo, gain_ci_high=dhi))
                group_values[group, size] = (value, draws)
        for size in (2, 3):
            for a, b in (("cross_family", "different_cnn"),
                         ("different_cnn", "related_resnet"),
                         ("different_cnn", "related_deep_resnet")):
                av, ad = group_values[a, size]
                bv, bd = group_values[b, size]
                lo, hi = np.quantile(ad-bd, [.025, .975])
                contrasts.append(dict(target=target.name, size=size, group_a=a, group_b=b,
                                      difference=av-bv, ci_low=lo, ci_high=hi))
    for filename, rows in (("architecture_summary.csv", summaries), ("architecture_contrasts.csv", contrasts)):
        path = args.results / filename
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(path)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
        for ax, target in zip(axes.flat, targets):
            for group in GROUPS:
                rows = [r for r in summaries if r["target"] == target and r["group"] == group]
                y = np.array([r["fooling_rate"] for r in rows])
                ax.errorbar([r["size"] for r in rows], y,
                            yerr=np.maximum(0, [y-[r["ci_low"] for r in rows],
                                               np.array([r["ci_high"] for r in rows])-y]),
                            marker="o", capsize=3, label=group)
            ax.set(title=target, xlabel="Ensemble size", ylabel="Fooling rate", xticks=[1, 2, 3], ylim=(0, 1))
        axes.flat[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(args.results / "architecture.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
