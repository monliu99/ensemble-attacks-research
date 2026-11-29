"""Shapley and interaction values on synthetic games with known answers.

Two checks are independent of the formulas in ensattack/shapley.py:
brute-force enumeration of player orderings, and the Moebius (Harsanyi
dividend) representation, where phi_i = sum_{T contains i} m(T)/|T| and
I_ij = sum_{T contains i,j} m(T)/(|T|-1).
"""

import itertools
import math

import numpy as np
import pytest

from ensattack.shapley import interaction_values, restrict, shapley_values


def table(n, fn):
    """Game table v[mask] for mask in 0..2^n-1, from fn(set_of_players)."""
    return np.array([fn({i for i in range(n) if m >> i & 1}) for m in range(2**n)], dtype=float)


def random_game(n, seed):
    # v[0] is left non-zero on purpose so the weight on the empty coalition is exercised.
    return np.random.default_rng(seed).random(2**n)


def brute_force_shapley(v, n):
    phi = np.zeros(n)
    for order in itertools.permutations(range(n)):
        mask = 0
        for i in order:
            phi[i] += v[mask | 1 << i] - v[mask]
            mask |= 1 << i
    return phi / math.factorial(n)


def moebius(v, n):
    m = np.zeros(2**n)
    for t in range(2**n):
        sub = t
        while True:  # all subsets of t, including 0
            m[t] += (-1) ** (bin(t).count("1") - bin(sub).count("1")) * v[sub]
            if sub == 0:
                break
            sub = (sub - 1) & t
    return m


@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("seed", [0, 1])
def test_shapley_matches_brute_force_orderings(n, seed):
    v = random_game(n, seed)
    np.testing.assert_allclose(shapley_values(v), brute_force_shapley(v, n), atol=1e-12)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_shapley_matches_moebius_formula(n):
    v = random_game(n, seed=7)
    m = moebius(v, n)
    expected = [sum(m[t] / bin(t).count("1") for t in range(2**n) if t >> i & 1) for i in range(n)]
    np.testing.assert_allclose(shapley_values(v), expected, atol=1e-12)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_interaction_matches_moebius_formula(n):
    v = random_game(n, seed=11)
    m = moebius(v, n)
    got = interaction_values(v)
    for i, j in itertools.combinations(range(n), 2):
        pair = 1 << i | 1 << j
        expected = sum(m[t] / (bin(t).count("1") - 1) for t in range(2**n) if t & pair == pair)
        assert got[i, j] == pytest.approx(expected, abs=1e-12)
        assert got[j, i] == pytest.approx(expected, abs=1e-12)


def test_efficiency_values_sum_to_grand_coalition():
    v = random_game(8, seed=3)
    assert shapley_values(v).sum() == pytest.approx(v[-1] - v[0], abs=1e-9)


def test_exact_dummy_player_gets_zero_credit_and_zero_interaction():
    # Player 3 never changes the payoff: v(S u {3}) = v(S).
    base = random_game(3, seed=5)
    v = table(4, lambda s: base[sum(1 << i for i in s if i != 3)])
    assert shapley_values(v)[3] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(interaction_values(v)[3], 0.0, atol=1e-12)


def test_symmetric_players_get_equal_credit():
    # Players 0 and 1 are interchangeable.
    v = table(4, lambda s: (len(s & {0, 1}) * 0.3 + (2 in s) * 0.5) ** 2 + 0.1 * (3 in s))
    phi = shapley_values(v)
    assert phi[0] == pytest.approx(phi[1], abs=1e-12)


def test_additive_game_returns_weights_and_no_interactions():
    w = np.array([0.1, 0.4, -0.2, 0.7])
    v = table(4, lambda s: sum(w[i] for i in s))
    np.testing.assert_allclose(shapley_values(v), w, atol=1e-12)
    np.testing.assert_allclose(interaction_values(v), 0.0, atol=1e-12)


def test_glove_game_known_values():
    # One left glove (player 0), two right gloves (players 1, 2); a pair is worth 1.
    v = table(3, lambda s: min(len(s & {0}), len(s & {1, 2})))
    np.testing.assert_allclose(shapley_values(v), [2 / 3, 1 / 6, 1 / 6], atol=1e-12)


def test_complementary_pair_has_interaction_plus_one():
    # Payoff only when 0 AND 1 are both present (unanimity game on {0, 1}).
    v = table(4, lambda s: float({0, 1} <= s))
    assert interaction_values(v)[0, 1] == pytest.approx(1.0, abs=1e-12)


def test_redundant_pair_has_interaction_minus_one():
    # Payoff when 0 OR 1 is present: each makes the other redundant.
    v = table(4, lambda s: float(bool(s & {0, 1})))
    assert interaction_values(v)[0, 1] == pytest.approx(-1.0, abs=1e-12)


def test_batched_tables_match_row_by_row():
    vs = np.stack([random_game(4, seed=s) for s in range(3)])
    np.testing.assert_allclose(shapley_values(vs), [shapley_values(v) for v in vs], atol=1e-12)
    np.testing.assert_allclose(interaction_values(vs), [interaction_values(v) for v in vs], atol=1e-12)


def test_rejects_table_whose_length_is_not_a_power_of_two():
    with pytest.raises(ValueError):
        shapley_values(np.zeros(10))


def test_restrict_builds_subgame_over_chosen_players():
    w = np.array([0.1, 0.4, -0.2, 0.7])
    v = table(4, lambda s: sum(w[i] for i in s))
    sub = restrict(v, [0, 2])
    assert sub.shape == (4,)
    np.testing.assert_allclose(shapley_values(sub), [0.1, -0.2], atol=1e-12)


def test_restrict_works_on_partially_filled_tables():
    # Like the null-model game: a 9-bit table where only some coalitions were run.
    v = np.full(2**9, np.nan)
    players = [0, 3, 8]
    for local in range(2**3):
        glob = sum(1 << players[k] for k in range(3) if local >> k & 1)
        v[glob] = bin(local).count("1")
    np.testing.assert_allclose(shapley_values(restrict(v, players)), [1, 1, 1], atol=1e-12)


def test_restrict_raises_when_a_needed_coalition_is_missing():
    v = np.full(2**9, np.nan)
    v[0] = 0.0
    with pytest.raises(ValueError, match="missing"):
        restrict(v, [0, 8])


def test_adding_a_constant_to_every_payoff_changes_nothing():
    v = random_game(5, seed=13)
    np.testing.assert_allclose(shapley_values(v + 0.37), shapley_values(v), atol=1e-12)
    np.testing.assert_allclose(interaction_values(v + 0.37), interaction_values(v), atol=1e-12)


def test_restrict_rejects_duplicate_players():
    with pytest.raises(ValueError, match="duplicate"):
        restrict(random_game(3, seed=0), [0, 0])


def test_cached_weight_matrices_cannot_be_modified_in_place():
    from ensattack.shapley import interaction_weights, shapley_weights
    with pytest.raises(ValueError):
        shapley_weights(4)[0, 0] = 1.0
    with pytest.raises(ValueError):
        interaction_weights(4)[0, 1, 0] = 1.0
