"""Bootstrap intervals for Shapley values, interactions, the useless model, and the
Shapley-vs-standalone rank correlation (issues #4 and #9). No new attacks.

    python scripts/bootstrap_report.py                 # writes results/analysis/*.csv
    python scripts/bootstrap_report.py --n-boot 5000   # tighter interval endpoints

Outputs (95% percentile intervals over image resamples, B = --n-boot):
  shapley_ci.csv          per target x surrogate: standalone fooling rate, phi, ranks by each
  interactions_ci.csv     per target (and the mean over targets) x surrogate pair: I_ij
  rank_correlation.csv    Spearman rho between phi and standalone fooling rate, within each target over
                          its 8 surrogates (the clean test of "does Shapley rank surrogates differently?")
                          and pooled over all 48 surrogate-target pairs (the issue's original spec). Pooling
                          mixes scales: target difficulty moves standalone rates a lot (mean 0.32 on BEiT vs
                          0.53 on ResNet-152), while efficiency pins each target's phi total to v(N), so the
                          pooled rho is attenuated relative to the within-target ones.
  null_model_ci.csv       phi of the random-init model in its 5-player subgame, per target, plus its
                          standalone fooling rate for scale

Intervals reflect image sampling only, not run-to-run GPU numerics (see ensattack/bootstrap.py).
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from scipy.stats import rankdata  # noqa: E402

from ensattack.bootstrap import (bootstrap_tables, fooled_matrix, percentile_interval, point_tables,  # noqa: E402
                                 spearman)
from ensattack.evaluate import game_tables  # noqa: E402
from ensattack.models import POOLS  # noqa: E402
from ensattack.results import load_npz, load_runs  # noqa: E402
from ensattack.shapley import interaction_values, restrict, shapley_values  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in row] for row in rows])


def ranks_desc(x: np.ndarray) -> np.ndarray:
    """1 = largest, along the last axis; ties share the best rank."""
    return rankdata(-x, method="min", axis=-1).astype(int)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, help="default: <results>/analysis")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = args.out or args.results / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    meta, clean = load_npz(args.results / "clean_preds.npz")
    pool = POOLS[meta["pool"]]
    names, targets = [s.name for s in pool.surrogates], meta["targets"]
    n, n_bits = len(names), pool.null_bit + 1
    runs = load_runs(args.results)

    f, correct = fooled_matrix(clean["target_preds"], runs, clean["labels"], n_bits)
    v = point_tables(f, correct)
    reference = game_tables(clean["target_preds"], runs, clean["labels"], n_bits)
    assert np.allclose(v, reference, equal_nan=True), "bootstrap point tables disagree with evaluate.game_tables"
    vb = bootstrap_tables(f, correct, n_boot=args.n_boot, seed=args.seed)

    try:
        main_v, main_b = restrict(v, list(range(n))), restrict(vb, list(range(n)))
    except ValueError as e:
        sys.exit(f"main game incomplete: {e}")
    singles = [1 << i for i in range(n)]
    alone, alone_b = main_v[:, singles], main_b[..., singles]            # [T, n], [B, T, n]
    phi, phi_b = shapley_values(main_v), shapley_values(main_b)         # [T, n], [B, T, n]
    inter, inter_b = interaction_values(main_v), interaction_values(main_b)

    alone_lo, alone_hi = percentile_interval(alone_b)
    phi_lo, phi_hi = percentile_interval(phi_b)
    rank_alone, rank_phi = ranks_desc(alone), ranks_desc(phi)
    write_csv(out / "shapley_ci.csv",
              ["target", "surrogate", "alone", "alone_lo", "alone_hi", "phi", "phi_lo", "phi_hi",
               "share_of_full", "rank_alone", "rank_phi"],
              [[targets[t], names[i], alone[t, i], alone_lo[t, i], alone_hi[t, i], phi[t, i], phi_lo[t, i],
                phi_hi[t, i], phi[t, i] / main_v[t, -1], int(rank_alone[t, i]), int(rank_phi[t, i])]
               for t in range(len(targets)) for i in range(n)])

    mean_inter, mean_inter_b = inter.mean(axis=0), inter_b.mean(axis=1)
    i_lo, i_hi = percentile_interval(inter_b)
    m_lo, m_hi = percentile_interval(mean_inter_b)
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            rows += [[targets[t], names[i], names[j], inter[t, i, j], i_lo[t, i, j], i_hi[t, i, j]]
                     for t in range(len(targets))]
            rows.append(["mean", names[i], names[j], mean_inter[i, j], m_lo[i, j], m_hi[i, j]])
    write_csv(out / "interactions_ci.csv", ["target", "surrogate_i", "surrogate_j", "I", "lo", "hi"], rows)

    pooled, pooled_b = spearman(phi.ravel(), alone.ravel()), spearman(phi_b.reshape(len(vb), -1),
                                                                      alone_b.reshape(len(vb), -1))
    within, within_b = spearman(phi, alone), spearman(phi_b, alone_b)   # [T], [B, T]
    rho_rows = [["pooled_48_pairs", pooled, *percentile_interval(pooled_b)],
                ["within_target_mean", within.mean(), *percentile_interval(within_b.mean(axis=1))]]
    w_lo, w_hi = percentile_interval(within_b)
    rho_rows += [[f"within_{targets[t]}", within[t], w_lo[t], w_hi[t]] for t in range(len(targets))]
    write_csv(out / "rank_correlation.csv", ["scope", "rho", "lo", "hi"], [[r[0], *map(float, r[1:])] for r in rho_rows])

    players = pool.null_partner_bits + [pool.null_bit]
    try:
        null_phi = shapley_values(restrict(v, players))[:, -1]
        null_b = shapley_values(restrict(vb, players))[..., -1]
        n_lo, n_hi = percentile_interval(null_b)
        alone_null = v[:, 1 << pool.null_bit]
        write_csv(out / "null_model_ci.csv",
                  ["target", "phi_null", "lo", "hi", "share_boot_above_0", "alone_null"],
                  [[targets[t], null_phi[t], n_lo[t], n_hi[t], float((null_b[:, t] > 0).mean()), alone_null[t]]
                   for t in range(len(targets))])
    except ValueError as e:
        print(f"useless-model subgame skipped: {e}")

    print(f"B = {args.n_boot} image resamples (seed {args.seed}); wrote {out}/")
    print("intervals reflect image sampling only, not run-to-run GPU numerics")
    print(f"Spearman rho(phi, standalone): pooled {pooled:.3f} [{rho_rows[0][2]:.3f}, {rho_rows[0][3]:.3f}], "
          f"within-target mean {within.mean():.3f} [{rho_rows[1][2]:.3f}, {rho_rows[1][3]:.3f}]")
    moved = int((rank_alone != rank_phi).sum())
    print(f"surrogate ranks that change between standalone and phi: {moved} of {rank_phi.size}")
    excl0 = int(((i_hi < 0) | (i_lo > 0))[:, np.triu_indices(n, 1)[0], np.triu_indices(n, 1)[1]].sum())
    print(f"pair interactions whose interval excludes 0: {excl0} of {len(targets) * n * (n - 1) // 2}")


if __name__ == "__main__":
    main()
