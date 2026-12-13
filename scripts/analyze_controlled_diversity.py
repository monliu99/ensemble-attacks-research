"""Estimate the gain from mixing the two non-target families at fixed ensemble size."""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ensattack.controlled_diversity import POOL, analyze, experiment_plan, load_predictions
from ensattack.models import POOLS


def plot(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rows if r["anchor"] == "overall"]
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.axvline(0, color="0.55", linestyle="--", linewidth=1)
    for i, row in enumerate(rows):
        ax.hlines(i, 100 * row["ci_low"], 100 * row["ci_high"], color="#286292", linewidth=2)
        ax.plot(100 * row["gain"], i, "o", color="#173f60")
    ax.set_yticks(range(len(rows)), [r["target"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Three-family minus two-family fooling rate (percentage points)")
    ax.set_title("Diversity gain with paired 95% image bootstrap intervals")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--results", type=Path, default=ROOT / "results" / POOL)
    source.add_argument("--existing-mlp", action="store_true",
                        help="print the six-triple Mixer pilot from the full pool, without writing files")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    if args.existing_mlp and args.plot:
        ap.error("--existing-mlp is a read-only preview")
    pool_name = "full" if args.existing_mlp else POOL
    directory = ROOT / "results" if args.existing_mlp else args.results
    pool = POOLS[pool_name]
    plan = experiment_plan(pool, existing_mlp=args.existing_mlp)
    try:
        predictions = load_predictions(directory, pool_name, pool, plan)
        rows, details = analyze(pool, plan, *predictions, args.n_bootstrap, args.seed)
    except (OSError, KeyError, ValueError) as exc:
        ap.error(str(exc))
    if args.existing_mlp:
        print("Exploratory full-pool subset (six triples, Mixer anchor only)")
    print("Target         Anchor          Two (%)  Three (%)  Gain (pp)   95% CI (pp)")
    for r in rows:
        print(f"{r['target']:14} {r['anchor']:14} {100*r['two_family_fr']:7.2f} "
              f"{100*r['three_family_fr']:9.2f} {100*r['gain']:+9.2f}   "
              f"[{100*r['ci_low']:+.2f}, {100*r['ci_high']:+.2f}]")
    if args.existing_mlp:
        return
    for name, data in [("diversity_summary", rows), ("diversity_ensembles", details)]:
        with (directory / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    if args.plot:
        plot(directory / "diversity.png", rows)


if __name__ == "__main__":
    main()
