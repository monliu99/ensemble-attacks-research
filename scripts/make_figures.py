"""Report figures (issue #5), drawn only from the CSVs in results/analysis/ (run
bootstrap_report.py first). Writes PDF (for LaTeX) and PNG (for preview) to results/figures/.

    python scripts/make_figures.py

  fig_shapley.*       per target: Shapley value (bar, 95% interval) and standalone fooling rate (dot)
                      on one fooling-rate axis, so the gap shows how much credit redundancy removes
  fig_interactions.*  pair interaction I_ij averaged over the 6 targets (negative = redundant)
  fig_phi_vs_alone.*  Shapley value vs standalone fooling rate, one panel per target, with rho
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from ensattack.models import POOLS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Categorical slots 1-3 of the reference palette (validated for color-vision deficiency);
# identity is also carried by axis labels and the legend, never color alone.
FAMILY_COLOR = {"cnn": "#257de0", "vit": "#f47230", "mlp": "#00b894"}
FAMILY_LABEL = {"cnn": "CNN", "vit": "Transformer", "mlp": "MLP"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
DIVERGING = LinearSegmentedColormap.from_list("red_gray_blue", ["#ec4647", "#efefef", "#257de0"])
WIDTH = 5.5  # NeurIPS text width, inches
DISPLAY = {"resnet50": "ResNet-50", "vgg16": "VGG-16", "densenet121": "DenseNet-121", "inception_v3": "Inception-v3",
           "vit_b16": "ViT-B/16", "deit_s": "DeiT-S", "swin_t": "Swin-T", "mixer_b16": "Mixer-B/16",
           "resnet152": "ResNet-152", "efficientnet_b0": "EfficientNet-B0", "convnext_t": "ConvNeXt-T",
           "pit_s": "PiT-S", "beit_b": "BEiT-B", "resmlp_s12": "ResMLP-12"}


def label(name: str) -> str:
    return DISPLAY.get(name, name)


def titled(target: str, target_family: dict) -> str:
    fam = target_family.get(target)
    return f"{label(target)} ({FAMILY_LABEL[fam]})" if fam in FAMILY_LABEL else label(target)

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def read(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, out: Path, stem: str) -> None:
    for ext in ("pdf", "png"):  # no creation date in the PDF, so reruns give identical files
        fig.savefig(out / f"{stem}.{ext}", dpi=200, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print(f"wrote {out / stem}.pdf/.png")


def family_legend(extra=()):
    return [Patch(color=c, label=FAMILY_LABEL[f]) for f, c in FAMILY_COLOR.items()] + list(extra)


def fig_shapley(rows, names, family, targets, target_family, out):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.6), sharex=True, sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, target in zip(axes.flat, targets):
        r = {row["surrogate"]: row for row in rows if row["target"] == target}
        phi = np.array([float(r[s]["phi"]) for s in names])
        err = np.array([[phi[k] - float(r[s]["phi_lo"]) for k, s in enumerate(names)],
                        [float(r[s]["phi_hi"]) - phi[k] for k, s in enumerate(names)]])
        alone = np.array([float(r[s]["alone"]) for s in names])
        ax.barh(y, phi, height=0.62, color=[FAMILY_COLOR[family[s]] for s in names], zorder=2)
        ax.errorbar(phi, y, xerr=err, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2, zorder=3)
        ax.scatter(alone, y, s=10, facecolors="white", edgecolors=INK2, linewidths=0.8, zorder=4)
        ax.set_title(titled(target, target_family), color=INK)
        ax.set_xlim(0, 1)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.tick_params(length=2)
    for ax in axes[:, 0]:
        ax.set_yticks(y, [label(s) for s in names])
    dot = Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK2, label="standalone")
    fig.legend(handles=family_legend([dot]), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.supxlabel("fooling rate: Shapley value (bar, 95% interval) vs. standalone attack (dot)", y=0.05,
                  fontsize=7, color=INK2)
    save(fig, out, "fig_shapley")


def fig_interactions(rows, names, out):
    n = len(names)
    m = np.full((n, n), np.nan)
    for row in rows:
        if row["target"] == "mean":
            i, j = names.index(row["surrogate_i"]), names.index(row["surrogate_j"])
            m[max(i, j), min(i, j)] = float(row["I"])
    m = 100 * m[1:, :-1]  # fooling-rate points; drop the empty first row and last column
    lim = np.nanmax(np.abs(m))
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    im = ax.imshow(m, cmap=DIVERGING, vmin=-lim, vmax=lim)
    for i in range(n - 1):
        for j in range(i + 1):
            val = m[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(val) > 0.6 * lim else INK)
    ax.set_xticks(range(n - 1), [label(s) for s in names[:-1]], rotation=45, ha="right")
    ax.set_yticks(range(n - 1), [label(s) for s in names[1:]])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("mean interaction (points)\nnegative = redundant", color=INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, out, "fig_interactions")


def fig_phi_vs_alone(rows, rho_rows, names, family, targets, target_family, out):
    rho = {r["scope"].removeprefix("within_"): r for r in rho_rows}
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.4), sharex=True, sharey=True)
    for ax, target in zip(axes.flat, targets):
        r = [row for row in rows if row["target"] == target]
        ax.scatter([float(x["alone"]) for x in r], [float(x["phi"]) for x in r], s=14,
                   c=[FAMILY_COLOR[family[x["surrogate"]]] for x in r], edgecolors="white", linewidths=0.5, zorder=3)
        q = rho[target]
        ax.text(0.97, 0.05, f"Spearman $\\rho$ = {float(q['rho']):.2f} [{float(q['lo']):.2f}, {float(q['hi']):.2f}]",
                transform=ax.transAxes, ha="right", va="bottom", color=INK, fontsize=6)
        ax.set_title(titled(target, target_family), color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, None)
        ax.grid(color=GRID, lw=0.5, zorder=0)
        ax.tick_params(length=2)
    for ax in axes[-1]:
        ax.set_xlabel("standalone fooling rate")
    for ax in axes[:, 0]:
        ax.set_ylabel("Shapley value")
    fig.legend(handles=family_legend(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "fig_phi_vs_alone")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, default=ROOT / "results" / "analysis")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "figures")
    ap.add_argument("--pool", default="full")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pool = POOLS[args.pool]
    names = [s.name for s in pool.surrogates]
    family = {s.name: s.family for s in pool.surrogates}
    target_family = {t.name: t.family for t in pool.targets}
    shapley = read(args.analysis / "shapley_ci.csv")
    targets = list(dict.fromkeys(row["target"] for row in shapley))
    fig_shapley(shapley, names, family, targets, target_family, args.out)
    fig_interactions(read(args.analysis / "interactions_ci.csv"), names, args.out)
    fig_phi_vs_alone(shapley, read(args.analysis / "rank_correlation.csv"), names, family, targets, target_family,
                     args.out)


if __name__ == "__main__":
    main()
