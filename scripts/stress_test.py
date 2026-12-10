"""Held-out-family stress test (issue #5): for each target, keep only the surrogates whose
architecture family differs from the target's, and recompute Shapley values in that subgame.
No new attacks: every subgame coalition is already in the main table.

    python scripts/stress_test.py          # writes results/analysis/stress_*.csv

Question: does the surrogate ranking survive when the target's own family is not available?
  stress_phi.csv   per target x surviving surrogate: phi in the subgame (95% interval), phi in
                   the full game, standalone fooling rate, and ranks by each
  stress_rho.csv   per target: Spearman rho of the subgame ranking against the full-game
                   ranking and against the standalone ranking, with 95% intervals
                   (NaN when fewer than 2 surrogates survive)
Intervals reflect image sampling only (see ensattack/bootstrap.py).
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from ensattack.bootstrap import load_game, percentile_interval, spearman  # noqa: E402
from ensattack.shapley import restrict, shapley_values  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def fmt(x):
    return f"{x:.6f}" if isinstance(x, float) else x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, help="default: <results>/analysis")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = args.out or args.results / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    game = load_game(args.results, n_boot=args.n_boot, seed=args.seed)
    pool, names, v, vb = game["pool"], game["names"], game["v"], game["vb"]
    n = len(names)
    try:
        full_phi = shapley_values(restrict(v, list(range(n))))
        full_phi_b = shapley_values(restrict(vb, list(range(n))))  # [B, T, n], once for all targets
    except ValueError as e:
        sys.exit(f"main game incomplete: {e}")

    phi_rows, rho_rows = [], []
    for t, target in enumerate(pool.targets):
        players = [i for i, s in enumerate(pool.surrogates) if s.family != target.family]
        if not players:
            continue
        sub, sub_b = shapley_values(restrict(v[t], players)), shapley_values(restrict(vb[:, t], players))
        lo, hi = percentile_interval(sub_b)
        alone = v[t, [1 << i for i in players]]
        full = full_phi[t, players]
        r_sub, r_full, r_alone = (rankdata(-x, method="min").astype(int) for x in (sub, full, alone))
        for k, i in enumerate(players):
            phi_rows.append([target.name, target.family, names[i], pool.surrogates[i].family, float(sub[k]),
                             float(lo[k]), float(hi[k]), float(full[k]), float(alone[k]),
                             int(r_sub[k]), int(r_full[k]), int(r_alone[k])])

        alone_b = vb[:, t][:, [1 << i for i in players]]
        full_b = full_phi_b[:, t, players]
        rho_full, rho_full_b = spearman(sub, full), spearman(sub_b, full_b)
        rho_alone, rho_alone_b = spearman(sub, alone), spearman(sub_b, alone_b)
        if len(players) >= 2:
            (f_lo, f_hi), (a_lo, a_hi) = percentile_interval(rho_full_b), percentile_interval(rho_alone_b)
        else:
            f_lo = f_hi = a_lo = a_hi = np.nan
        rho_rows.append([target.name, target.family, len(players), float(rho_full), float(f_lo), float(f_hi),
                         float(rho_alone), float(a_lo), float(a_hi)])

    with open(out / "stress_phi.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "target_family", "surrogate", "surrogate_family", "phi_sub", "phi_sub_lo",
                    "phi_sub_hi", "phi_full", "alone", "rank_sub", "rank_full", "rank_alone"])
        w.writerows([[fmt(x) for x in row] for row in phi_rows])
    with open(out / "stress_rho.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "target_family", "n_players", "rho_vs_full", "lo", "hi",
                    "rho_vs_alone", "alone_lo", "alone_hi"])
        w.writerows([[fmt(x) for x in row] for row in rho_rows])

    print(f"B = {args.n_boot} image resamples (seed {args.seed}); wrote {out}/stress_phi.csv, stress_rho.csv")
    for r in rho_rows:
        print(f"  {r[0]:>16} ({r[1]}, {r[2]} other-family surrogates): rho vs full-game ranking {r[3]:+.2f} "
              f"[{r[4]:+.2f}, {r[5]:+.2f}], vs standalone {r[6]:+.2f} [{r[7]:+.2f}, {r[8]:+.2f}]")


if __name__ == "__main__":
    main()
