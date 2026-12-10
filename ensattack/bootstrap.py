"""Image bootstrap for the fooling-rate game tables (no new attacks).

Each replicate redraws the N images with replacement and recomputes every v_t(S) on
that draw as (fooled, clean-correct images) / (clean-correct images), the same ratio as
evaluate.fooling_rate. One draw is shared by all targets and coalitions, so replicates
of Shapley values, interactions and rank correlations stay paired.

Only image sampling is captured. Run-to-run GPU numerics are a separate noise source
(two GPUs gave fooling rates up to ~1.7 points apart for the same attack).
"""

import numpy as np
from scipy.stats import rankdata


def fooled_matrix(clean: np.ndarray, runs: dict, labels: np.ndarray, n_bits: int):
    """F[t, mask, i] = 1 if image i is clean-correct on target t and the attack from
    `mask` fools t on it, else 0; rows of coalitions never run are NaN. Also returns
    correct[t, i] = 1 if t classifies image i correctly when clean.

    clean: [T, N] clean predictions; runs: {mask: [T, N] adversarial predictions}.
    The empty coalition (mask 0) is no attack, so it fools nothing.
    """
    correct = (clean == labels).astype(float)
    if (correct.sum(axis=1) == 0).any():
        raise ValueError("a target classifies no image correctly when clean, so its fooling rate is undefined")
    f = np.full((clean.shape[0], 2**n_bits, clean.shape[1]), np.nan)
    f[:, 0, :] = 0.0
    for mask, adv in runs.items():
        f[:, mask, :] = correct * (adv != labels)
    return f, correct


def tables_from_counts(f: np.ndarray, correct: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """v[b, t, mask] for image weights counts[b, i] (how often image i is drawn in replicate b)."""
    t, m, n = f.shape
    counts = np.atleast_2d(np.asarray(counts, dtype=float))
    fooled = (f.reshape(t * m, n) @ counts.T).T.reshape(len(counts), t, m)  # NaN rows stay NaN
    denom = counts @ correct.T                                               # [B, T]
    if (denom == 0).any():
        raise ValueError("a replicate drew no clean-correct image for some target; its fooling rate is undefined")
    return fooled / denom[:, :, None]


def point_tables(f: np.ndarray, correct: np.ndarray) -> np.ndarray:
    """v[t, mask] on the original images (every image drawn once)."""
    return tables_from_counts(f, correct, np.ones(f.shape[-1]))[0]


def bootstrap_tables(f: np.ndarray, correct: np.ndarray, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """v[b, t, mask] for n_boot image resamples of size N, shared across targets and coalitions."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    n = f.shape[-1]
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=n_boot)
    return tables_from_counts(f, correct, counts)


def percentile_interval(samples: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval over the first (replicate) axis."""
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(samples, [tail, 100 - tail], axis=0)
    return lo, hi


def spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman rank correlation along the last axis (average ranks for ties), batched over the rest.
    NaN where either input is constant (rho is undefined there), without a warning."""
    ra, rb = rankdata(a, axis=-1), rankdata(b, axis=-1)
    ra = ra - ra.mean(axis=-1, keepdims=True)
    rb = rb - rb.mean(axis=-1, keepdims=True)
    denom = np.sqrt((ra**2).sum(axis=-1) * (rb**2).sum(axis=-1))
    num = (ra * rb).sum(axis=-1)
    return np.divide(num, denom, out=np.full(np.shape(num), np.nan), where=denom > 0)


def load_game(results_dir, n_boot: int = 2000, seed: int = 0) -> dict:
    """Point and bootstrap game tables for a finished results folder.

    Returns pool, surrogate names, target names, v [T, 2^bits] and vb [B, T, 2^bits]
    (bits = surrogates + the null model; coalitions never run are NaN).
    """
    from pathlib import Path

    from .evaluate import game_tables
    from .models import POOLS
    from .results import load_npz, load_runs

    meta, clean = load_npz(Path(results_dir) / "clean_preds.npz")
    pool = POOLS[meta["pool"]]
    n_bits = pool.null_bit + 1
    runs = load_runs(results_dir)
    f, correct = fooled_matrix(clean["target_preds"], runs, clean["labels"], n_bits)
    v = point_tables(f, correct)
    if not np.allclose(v, game_tables(clean["target_preds"], runs, clean["labels"], n_bits), equal_nan=True):
        raise AssertionError("bootstrap point tables disagree with evaluate.game_tables")
    return {"pool": pool, "names": [s.name for s in pool.surrogates], "targets": meta["targets"],
            "v": v, "vb": bootstrap_tables(f, correct, n_boot=n_boot, seed=seed)}
