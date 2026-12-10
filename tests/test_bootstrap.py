import numpy as np
import pytest
from scipy.stats import spearmanr

from ensattack.bootstrap import (bootstrap_tables, fooled_matrix, percentile_interval, point_tables, spearman,
                                 tables_from_counts)
from ensattack.evaluate import fooling_rate, game_tables
from ensattack.shapley import shapley_values


def synthetic(n_targets=3, n_images=200, n_bits=3, seed=1, skip=()):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 5, n_images)
    clean = np.where(rng.random((n_targets, n_images)) < 0.8, labels, (labels + 1) % 5)
    runs = {m: np.where(rng.random((n_targets, n_images)) < 0.3 + 0.1 * bin(m).count("1"), (labels + 2) % 5, labels)
            for m in range(1, 2**n_bits) if m not in skip}
    return clean, runs, labels, n_bits


def test_point_tables_match_game_tables():
    clean, runs, labels, n_bits = synthetic()
    f, correct = fooled_matrix(clean, runs, labels, n_bits)
    np.testing.assert_allclose(point_tables(f, correct), game_tables(clean, runs, labels, n_bits))


def test_one_replicate_equals_fooling_rate_on_explicitly_resampled_images():
    clean, runs, labels, n_bits = synthetic()
    f, correct = fooled_matrix(clean, runs, labels, n_bits)
    idx = np.random.default_rng(7).integers(0, len(labels), len(labels))
    counts = np.bincount(idx, minlength=len(labels))
    v = tables_from_counts(f, correct, counts)[0]
    for t in range(clean.shape[0]):
        for m, adv in runs.items():
            assert v[t, m] == pytest.approx(fooling_rate(clean[t, idx], adv[t, idx], labels[idx]))
    assert (v[:, 0] == 0).all()


def test_missing_coalitions_stay_nan_and_others_are_finite():
    clean, runs, labels, n_bits = synthetic(skip={5})
    f, correct = fooled_matrix(clean, runs, labels, n_bits)
    vb = bootstrap_tables(f, correct, n_boot=50, seed=0)
    assert vb.shape == (50, clean.shape[0], 2**n_bits)
    assert np.isnan(vb[:, :, 5]).all()
    assert np.isfinite(np.delete(vb, 5, axis=2)).all()


def test_bootstrap_is_seeded_and_centered():
    clean, runs, labels, n_bits = synthetic(n_images=400)
    f, correct = fooled_matrix(clean, runs, labels, n_bits)
    a = bootstrap_tables(f, correct, n_boot=400, seed=3)
    np.testing.assert_array_equal(a, bootstrap_tables(f, correct, n_boot=400, seed=3))
    phi, phi_b = shapley_values(point_tables(f, correct)), shapley_values(a)
    lo, hi = percentile_interval(phi_b)
    assert ((lo <= phi) & (phi <= hi)).all()
    np.testing.assert_allclose(phi_b.mean(axis=0), phi, atol=0.01)


def test_target_with_no_correct_image_is_rejected():
    clean, runs, labels, n_bits = synthetic()
    clean[0] = (labels + 1) % 5
    with pytest.raises(ValueError, match="no image correctly"):
        fooled_matrix(clean, runs, labels, n_bits)


def test_spearman_matches_scipy_and_batches():
    rng = np.random.default_rng(0)
    a, b = rng.random((4, 48)), rng.random((4, 48))
    b[1] = a[1] ** 3  # monotone: rho = 1
    rho = spearman(a, b)
    assert rho.shape == (4,)
    for k in range(4):
        assert rho[k] == pytest.approx(spearmanr(a[k], b[k]).statistic)
    assert rho[1] == pytest.approx(1.0)
    ties = np.array([1.0, 1.0, 2.0, 3.0])
    assert spearman(ties, np.array([4.0, 3.0, 2.0, 1.0])) == pytest.approx(spearmanr(ties, [4, 3, 2, 1]).statistic)


def test_guards_zero_denominator_and_constant_input():
    clean, runs, labels, n_bits = synthetic()
    f, correct = fooled_matrix(clean, runs, labels, n_bits)
    with pytest.raises(ValueError, match="no clean-correct image"):
        tables_from_counts(f, correct, np.zeros(len(labels)))
    rho = spearman(np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]]), np.array([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]]))
    assert np.isnan(rho[0]) and rho[1] == pytest.approx(-1.0)


def test_analysis_scripts_end_to_end_on_a_synthetic_results_folder(tmp_path):
    """Tiny pool: 3 surrogates (bits 0-2), null model at bit 3 with partners at bits 0 and 1."""
    import csv
    import subprocess
    import sys
    from pathlib import Path

    from ensattack.coalitions import null_masks
    from ensattack.models import POOLS
    from ensattack.results import coalition_path, save_npz_atomic

    pool = POOLS["tiny"]
    rng = np.random.default_rng(0)
    n_images, n_targets = 300, len(pool.targets)
    labels = rng.integers(0, 5, n_images)
    clean = np.where(rng.random((n_targets, n_images)) < 0.8, labels, (labels + 1) % 5)
    save_npz_atomic(tmp_path / "clean_preds.npz",
                    {"pool": "tiny", "n_images": n_images, "targets": [t.name for t in pool.targets]},
                    labels=labels, target_preds=clean)
    masks = list(range(1, 2 ** len(pool.surrogates))) + null_masks(pool.null_partner_bits, pool.null_bit)
    for m in masks:
        p = 0.2 + 0.15 * bin(m).count("1") + 0.05 * rng.random()
        preds = np.where(rng.random((n_targets, n_images)) < p, (labels + 2) % 5, labels)
        save_npz_atomic(coalition_path(tmp_path, m), {"mask": m}, preds=preds)

    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, str(root / "scripts/bootstrap_report.py"), "--results", str(tmp_path),
                          "--n-boot", "20"], capture_output=True, text=True, check=True).stdout
    assert "Spearman rho" in out

    def read(name):
        with open(tmp_path / "analysis" / name) as f:
            return list(csv.DictReader(f))

    n = len(pool.surrogates)
    pairs = n * (n - 1) // 2
    expected = {"shapley_ci.csv": n_targets * n, "interactions_ci.csv": pairs * (n_targets + 1),
                "rank_correlation.csv": 2 + n_targets, "null_model_ci.csv": n_targets}
    for name, rows in expected.items():
        table = read(name)
        assert len(table) == rows, name
        for row in table:
            lo, hi = (row.get("lo") or row.get("phi_lo")), (row.get("hi") or row.get("phi_hi"))
            assert np.isfinite(float(lo)) and np.isfinite(float(hi)) and float(lo) <= float(hi), (name, row)

    # stress test: both tiny targets are CNNs, so only deit_tiny survives (rho undefined -> NaN, not a crash)
    subprocess.run([sys.executable, str(root / "scripts/stress_test.py"), "--results", str(tmp_path),
                    "--n-boot", "20"], capture_output=True, text=True, check=True)
    stress = read("stress_phi.csv")
    assert {r["surrogate"] for r in stress} == {"deit_tiny"} and len(stress) == n_targets
    assert all(r["rho_vs_full"] == "nan" for r in read("stress_rho.csv"))

    figs = tmp_path / "figures"
    subprocess.run([sys.executable, str(root / "scripts/make_figures.py"), "--analysis", str(tmp_path / "analysis"),
                    "--out", str(figs), "--pool", "tiny"], capture_output=True, text=True, check=True)
    for stem in ("fig_shapley", "fig_interactions", "fig_phi_vs_alone"):
        assert (figs / f"{stem}.pdf").stat().st_size > 0
