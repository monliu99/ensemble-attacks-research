"""Exact Shapley values and Shapley interaction indices from a full game table.

A game on n players is an array v of length 2^n, where v[mask] is the payoff of
the coalition whose members are the set bits of mask (v[0] is the empty set).
Both quantities are linear in v, so they are computed as fixed weight matrices:
phi = W v and I = W2 v. That makes bootstrapping a matrix multiply over a batch
of resampled tables (shape [..., 2^n]).

  phi_i  = sum_{S not containing i} |S|!(n-|S|-1)!/n! * [v(S+i) - v(S)]
  I_ij   = sum_{S not containing i,j} |S|!(n-|S|-2)!/(n-1)! *
           [v(S+i+j) - v(S+i) - v(S+j) + v(S)]          (Grabisch 1999)
"""

from functools import lru_cache
from math import factorial

import numpy as np


def _n_players(v: np.ndarray) -> int:
    size = v.shape[-1]
    n = size.bit_length() - 1
    if size < 2 or size != 1 << n:
        raise ValueError(f"table length must be 2^n with n >= 1, got {size}")
    return n


@lru_cache(maxsize=None)
def _bits(n: int) -> tuple[np.ndarray, np.ndarray]:
    masks = np.arange(2**n)
    bits = (masks[None, :] >> np.arange(n)[:, None]) & 1  # [n, 2^n]
    return _read_only(bits), _read_only(bits.sum(axis=0))


def _read_only(a: np.ndarray) -> np.ndarray:
    """Cached arrays are shared by every caller, so block in-place edits."""
    a.setflags(write=False)
    return a


@lru_cache(maxsize=None)
def shapley_weights(n: int) -> np.ndarray:
    """W with shape [n, 2^n] such that phi = W @ v."""
    bits, size = _bits(n)
    w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)] + [0.0])
    with_i = w[np.clip(size - 1, 0, n)]  # v(S+i) enters with +w(|S|), |S| = |T| - 1
    without_i = w[np.minimum(size, n)]   # v(S) enters with -w(|S|)
    return _read_only(np.where(bits == 1, with_i, -without_i))


@lru_cache(maxsize=None)
def interaction_weights(n: int) -> np.ndarray:
    """W2 with shape [n, n, 2^n] such that I[i, j] = W2[i, j] @ v (zero diagonal)."""
    if n < 2:
        raise ValueError("interactions need at least 2 players")
    bits, size = _bits(n)
    w2 = np.array([factorial(s) * factorial(n - s - 2) / factorial(n - 1) for s in range(n - 1)] + [0.0])
    a, b = bits[:, None, :], bits[None, :, :]
    s = np.clip(size[None, None, :] - a - b, 0, n - 1)  # |S| after removing i and j
    sign = np.where(a == b, 1.0, -1.0)
    out = sign * w2[s]
    out[np.arange(n), np.arange(n), :] = 0.0
    return _read_only(out)


def shapley_values(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v @ shapley_weights(_n_players(v)).T


def interaction_values(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.einsum("...m,ijm->...ij", v, interaction_weights(_n_players(v)))


def restrict(v, players: list[int]) -> np.ndarray:
    """Subgame over `players` (global bit indices), as a table of length 2^len(players).

    Works on partially filled tables (NaN = coalition never run) and raises if the
    subgame needs a coalition that is missing.
    """
    v = np.asarray(v, dtype=float)
    k = len(players)
    if len(set(players)) != k:
        raise ValueError(f"duplicate players in {players}")
    glob = [sum(1 << players[b] for b in range(k) if local >> b & 1) for local in range(2**k)]
    sub = v[..., glob]
    if np.isnan(sub).any():
        missing = sorted({glob[i] for i in np.argwhere(np.isnan(sub))[:, -1]})
        raise ValueError(f"subgame over players {players} has missing coalitions: {missing[:10]}")
    return sub
