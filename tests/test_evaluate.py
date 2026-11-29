import numpy as np
import pytest

from ensattack.evaluate import fooling_rate, game_tables
from ensattack.results import coalition_path, finished_masks, load_npz, save_npz_atomic


def test_fooling_rate_counts_only_images_the_target_got_right_when_clean():
    labels = np.array([0, 1, 2, 3])
    clean = np.array([0, 1, 9, 3])   # image 2 already wrong: excluded
    adv = np.array([5, 1, 9, 7])     # images 0 and 3 fooled, image 1 not
    assert fooling_rate(clean, adv, labels) == pytest.approx(2 / 3)


def test_game_tables_fill_run_coalitions_and_mark_the_rest_missing():
    labels = np.array([0, 1])
    clean = np.array([[0, 1], [0, 5]])                    # 2 targets x 2 images
    runs = {0b01: np.array([[9, 1], [9, 5]]),             # fools image 0 on both targets
            0b11: np.array([[9, 9], [0, 5]])}
    v = game_tables(clean, runs, labels, n_bits=2)
    assert v.shape == (2, 4)
    assert v[0, 0] == 0.0 and v[1, 0] == 0.0               # empty coalition: no attack, nothing fooled
    np.testing.assert_allclose(v[:, 0b01], [0.5, 1.0])
    np.testing.assert_allclose(v[:, 0b11], [1.0, 0.0])
    assert np.isnan(v[:, 0b10]).all()


def test_atomic_save_round_trips_arrays_and_metadata(tmp_path):
    path = tmp_path / "sub" / "007.npz"
    save_npz_atomic(path, {"mask": 7, "pool": "tiny"}, preds=np.arange(6, dtype=np.int16).reshape(2, 3))
    meta, arrays = load_npz(path)
    assert meta == {"mask": 7, "pool": "tiny"}
    np.testing.assert_array_equal(arrays["preds"], np.arange(6).reshape(2, 3))
    assert [p.name for p in path.parent.iterdir()] == ["007.npz"]  # no temp files left behind


def test_fooling_rate_refuses_a_target_with_no_clean_correct_images():
    with pytest.raises(ValueError, match="no image"):
        fooling_rate(np.array([1, 1]), np.array([1, 1]), np.array([0, 0]))


def test_finished_masks_skips_matching_runs_and_rejects_stale_ones(tmp_path):
    settings = {"pool": "full", "n_images": 1000, "eps": 16 / 255, "steps": 10, "mu": 1.0}
    save_npz_atomic(coalition_path(tmp_path, 3), {"mask": 3, **settings}, preds=np.zeros((1, 1)))
    assert finished_masks(tmp_path, [1, 3, 5], settings) == {3}

    # A leftover file from a 20-image test must not be silently counted as done.
    save_npz_atomic(coalition_path(tmp_path, 5), {"mask": 5, **settings, "n_images": 20}, preds=np.zeros((1, 1)))
    with pytest.raises(ValueError, match="005"):
        finished_masks(tmp_path, [1, 3, 5], settings)
