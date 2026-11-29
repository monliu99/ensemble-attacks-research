"""Shapley values, interactions and the efficiency check from finished coalition runs.

    python scripts/shapley_table.py --results results [--plot results/shapley.png]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ensattack.evaluate import game_tables  # noqa: E402
from ensattack.models import POOLS  # noqa: E402
from ensattack.results import load_npz, load_runs  # noqa: E402
from ensattack.shapley import interaction_values, restrict, shapley_values  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--plot", type=Path, help="save a Shapley bar chart per target here")
    args = ap.parse_args()

    meta, clean = load_npz(args.results / "clean_preds.npz")
    pool = POOLS[meta["pool"]]
    names = [s.name for s in pool.surrogates]
    targets = meta["targets"]
    v = game_tables(clean["target_preds"], load_runs(args.results), clean["labels"], n_bits=pool.null_bit + 1)

    try:
        main_game = restrict(v, list(range(len(names))))
    except ValueError as e:
        sys.exit(f"main game incomplete: {e}")
    phi, inter = shapley_values(main_game), interaction_values(main_game)
    standalone = main_game[:, [1 << i for i in range(len(names))]]

    print(f"Main game: {len(names)} surrogates, {main_game.shape[1] - 1} coalitions, {meta['n_images']} images\n")
    print(f"{'surrogate':>14} | " + " | ".join(f"{t[:14]:>14}" for t in targets))
    print(f"{'':>14} | " + " | ".join(f"{'alone':>6} {'phi':>7}" for _ in targets))
    for i, name in enumerate(names):
        print(f"{name:>14} | " + " | ".join(f"{standalone[t, i]:6.3f} {phi[t, i]:7.3f}" for t in range(len(targets))))
    print(f"{'all together':>14} | " + " | ".join(f"{main_game[t, -1]:6.3f} {phi[t].sum():7.3f}" for t in range(len(targets))))
    gap = np.abs(phi.sum(axis=1) - main_game[:, -1]).max()
    print(f"\nefficiency: max |sum(phi) - v(N)| over targets = {gap:.2e}")

    mean_inter = inter.mean(axis=0)
    pairs = sorted(((mean_inter[i, j], names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))))
    print("pair interactions, mean over targets (negative = redundant, positive = complementary):")
    print(f"  lowest:  {pairs[0][1]} + {pairs[0][2]}  {pairs[0][0]:+.3f}")
    print(f"  highest: {pairs[-1][1]} + {pairs[-1][2]}  {pairs[-1][0]:+.3f}")

    players = pool.null_partner_bits + [pool.null_bit]
    try:
        null_phi = shapley_values(restrict(v, players))
        print(f"\nuseless-model subgame ({', '.join(pool.null_partners)} + {pool.null.name}):")
        for t, target in enumerate(targets):
            print(f"  {target:>18}: phi({pool.null.name}) = {null_phi[t, -1]:+.4f}")
    except ValueError:
        print("\nuseless-model subgame: not run yet")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(targets), figsize=(3.2 * len(targets), 3), sharey=True)
        for ax, t in zip(np.atleast_1d(axes), range(len(targets))):
            ax.barh(names, phi[t])
            ax.set_title(targets[t], fontsize=9)
            ax.axvline(0, color="k", lw=0.5)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"saved {args.plot}")


if __name__ == "__main__":
    main()
