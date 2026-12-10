"""LaTeX tables for the report, written from results/ and results/analysis/ (run the analysis
scripts first), and the figures copied next to them so report/ compiles on its own (e.g., on Overleaf).

    python scripts/make_tables.py      # -> report/tables/*.tex, report/figures/*.pdf

  tab_models.tex    model pool with clean top-1 accuracy (results/timing.json)
  tab_main.tex      per target: full-ensemble and best single-surrogate fooling rate, Shapley-vs-standalone
                    rank correlation, held-out-family rank correlation, random model's Shapley value
  tab_shapley.tex   appendix: every Shapley value with its standalone fooling rate
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ensattack.models import POOLS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DISPLAY = {"resnet50": "ResNet-50", "vgg16": "VGG-16", "densenet121": "DenseNet-121", "inception_v3": "Inception-v3",
           "vit_b16": "ViT-B/16", "deit_s": "DeiT-S", "swin_t": "Swin-T", "mixer_b16": "Mixer-B/16",
           "resnet152": "ResNet-152", "efficientnet_b0": "EfficientNet-B0", "convnext_t": "ConvNeXt-T",
           "pit_s": "PiT-S", "beit_b": "BEiT-B", "resmlp_s12": "ResMLP-12", "random_resnet50": "random ResNet-50"}
FAMILY = {"cnn": "CNN", "vit": "Transformer", "mlp": "MLP"}
FIGURES = [ROOT / "results/figures" / f for f in ("fig_shapley.pdf", "fig_interactions.pdf", "fig_phi_vs_alone.pdf")] + \
          [ROOT / "20261021_project-proposal/proposal/figures" / f for f in ("eda_samples.pdf", "eda_stats.pdf")]


def read(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def signed(x: float, d: int = 3) -> str:
    return f"{x:+.{d}f}".replace("-", "$-$")


def tab_models(pool, timing) -> str:
    acc = timing["clean_accuracy"]
    rows = []
    for fam in ("cnn", "vit", "mlp"):
        s = ", ".join(f"{DISPLAY[m.name]} ({100 * acc[m.name]:.1f})" for m in pool.surrogates if m.family == fam)
        t = ", ".join(f"{DISPLAY[m.name]} ({100 * acc[m.name]:.1f})" for m in pool.targets if m.family == fam)
        rows.append(f"    {FAMILY[fam]} & {s} & {t} \\\\")
    return "\n".join([
        r"\begin{table}[t]",
        r"  \caption{Model pool, with clean top-1 accuracy (\%) on the 1,000 images. Targets are never used to craft",
        r"  an attack. The random-init ResNet-50 used as a useless-model baseline scores "
        f"{100 * acc['random_resnet50']:.1f}\\%.}}",
        r"  \label{tab:models}",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{p{0.11\linewidth}p{0.47\linewidth}p{0.36\linewidth}}",
        r"    \toprule",
        r"    Family & Surrogates (8) & Held-out targets (6) \\",
        r"    \midrule",
        *rows,
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]) + "\n"


def tab_main(pool, shapley, rho, stress, null) -> str:
    rho = {r["scope"]: r for r in rho}
    stress = {r["target"]: r for r in stress}
    null = {r["target"]: r for r in null}
    lines = []
    for t in pool.targets:
        rows = [r for r in shapley if r["target"] == t.name]
        full = sum(float(r["phi"]) for r in rows)  # efficiency: Shapley values sum to v(N)
        best = max(rows, key=lambda r: float(r["alone"]))
        q, s, z = rho[f"within_{t.name}"], stress[t.name], null[t.name]
        lines.append(
            f"    {DISPLAY[t.name]} ({FAMILY[t.family]}) & {full:.3f} & {DISPLAY[best['surrogate']]}, {float(best['alone']):.3f}"
            f" & {float(q['rho']):.2f} [{float(q['lo']):.2f}, {float(q['hi']):.2f}]"
            f" & {float(s['rho_vs_full']):.2f} ({s['n_players']})"
            f" & {signed(float(z['phi_null']))} [{signed(float(z['lo']))}, {signed(float(z['hi']))}] \\\\")
    m = rho["within_target_mean"]
    p = rho["pooled_48_pairs"]
    return "\n".join([
        r"\begin{table}[t]",
        r"  \caption{Main results per target. \emph{All 8}: fooling rate of the equal-weight ensemble of all eight",
        r"  surrogates. \emph{Best single}: the strongest surrogate on its own (the standalone baseline).",
        r"  \emph{Spearman $\rho$}: rank agreement between the eight surrogates' Shapley values and their standalone",
        r"  fooling rates. \emph{Held-out family}: the same agreement between Shapley values in the subgame without",
        r"  the target's own family (number of surrogates left) and in the full game. \emph{Random model}: Shapley value",
        r"  of a random-init ResNet-50 in a five-player subgame. Brackets are 95\% bootstrap intervals over images",
        f"  (2,000 resamples). Mean within-target $\\rho$ = {float(m['rho']):.2f} [{float(m['lo']):.2f}, {float(m['hi']):.2f}];",
        f"  pooled over all 48 surrogate--target pairs, $\\rho$ = {float(p['rho']):.2f} [{float(p['lo']):.2f}, {float(p['hi']):.2f}].}}",
        r"  \label{tab:main}",
        r"  \centering",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \begin{tabular}{lccccc}",
        r"    \toprule",
        r"    Target & All 8 & Best single & Spearman $\rho$ & Held-out family & Random model \\",
        r"    \midrule",
        *lines,
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]) + "\n"


def tab_shapley(pool, shapley) -> str:
    cell = {(r["target"], r["surrogate"]): r for r in shapley}
    half = max(max(float(r["phi"]) - float(r["phi_lo"]), float(r["phi_hi"]) - float(r["phi"])) for r in shapley)
    lines = [f"    {DISPLAY[s.name]} & " + " & ".join(
        f"{float(cell[t.name, s.name]['phi']):.3f} ({float(cell[t.name, s.name]['alone']):.3f})" for t in pool.targets)
        + r" \\" for s in pool.surrogates]
    total = " & ".join(f"{sum(float(cell[t.name, s.name]['phi']) for s in pool.surrogates):.3f}" for t in pool.targets)
    return "\n".join([
        r"\begin{table}[h]",
        r"  \caption{Shapley value of every surrogate on every target, with its standalone fooling rate in",
        f"  parentheses. The largest half-width of any 95\\% interval is {half:.3f}. The last row is the sum of the",
        r"  Shapley values, which equals the full ensemble's fooling rate (efficiency).}",
        r"  \label{tab:shapley}",
        r"  \centering",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \begin{tabular}{l" + "c" * len(pool.targets) + "}",
        r"    \toprule",
        "    Surrogate & " + " & ".join(DISPLAY[t.name] for t in pool.targets) + r" \\",
        r"    \midrule",
        *lines,
        r"    \midrule",
        f"    Sum & {total} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--report", type=Path, default=ROOT / "report")
    args = ap.parse_args()
    analysis, tables, figs = args.results / "analysis", args.report / "tables", args.report / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    pool = POOLS["full"]
    timing = json.loads((args.results / "timing.json").read_text())
    shapley = read(analysis / "shapley_ci.csv")
    (tables / "tab_models.tex").write_text(tab_models(pool, timing))
    (tables / "tab_main.tex").write_text(tab_main(pool, shapley, read(analysis / "rank_correlation.csv"),
                                                  read(analysis / "stress_rho.csv"),
                                                  read(analysis / "null_model_ci.csv")))
    (tables / "tab_shapley.tex").write_text(tab_shapley(pool, shapley))
    for f in FIGURES:
        shutil.copyfile(f, figs / f.name)
    print(f"wrote {tables}/tab_{{models,main,shapley}}.tex and copied {len(FIGURES)} figures to {figs}/")


if __name__ == "__main__":
    main()
