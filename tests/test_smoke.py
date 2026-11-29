"""End-to-end runs with the tiny model pool (downloads ~100 MB of weights the first time).

Run with:  pytest -m slow
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ensattack.data import DATA_DIR, load_images, load_labels
from ensattack.evaluate import game_tables, predict
from ensattack.models import POOLS, load_model
from ensattack.results import load_npz, load_runs
from ensattack.runner import pick_device
from ensattack.shapley import restrict, shapley_values

ROOT = Path(__file__).resolve().parents[1]
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (DATA_DIR / "images.csv").exists(), reason="dataset not downloaded"),
]


def run(*args, check=True):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, check=check)


def test_label_offset_matters_for_a_pretrained_model():
    ids, labels = load_labels()
    model = load_model(POOLS["tiny"].surrogates[0], pick_device("auto"))
    preds = predict(model, load_images(ids[:100]), pick_device("auto"), batch_size=25)
    assert np.mean(preds == labels[:100]) > 0.6        # with the -1 fix
    assert np.mean(preds == labels[:100] + 1) < 0.05   # raw CSV labels would look like a broken model


def test_tiny_pipeline_end_to_end(tmp_path):
    base = ["scripts/run_coalitions.py", "--pool", "tiny", "--n-images", "20", "--batch-size", "10", "--out", str(tmp_path)]

    # Coalition runs refuse to start until the clean-prediction pre-step has run.
    r = run(*base, "--game", "all", check=False)
    assert r.returncode != 0 and "clean_preds" in r.stderr

    run(*base, "--clean-only")
    run(*base, "--game", "all", "--chunk", "0", "--n-chunks", "2")
    run(*base, "--game", "all", "--chunk", "1", "--n-chunks", "2")

    pool = POOLS["tiny"]
    n_main, n_null = 2 ** len(pool.surrogates) - 1, 2 ** len(pool.null_partners)
    assert len(list((tmp_path / "coalitions").glob("*.npz"))) == n_main + n_null

    # Re-running is safe: every finished coalition is skipped.
    r = run(*base, "--game", "all")
    assert f"skipped {n_main + n_null}" in r.stdout

    meta, clean = load_npz(tmp_path / "clean_preds.npz")
    v = game_tables(clean["target_preds"], load_runs(tmp_path), clean["labels"], n_bits=pool.null_bit + 1)
    main = restrict(v, list(range(len(pool.surrogates))))
    np.testing.assert_allclose(shapley_values(main).sum(axis=-1), main[:, -1], atol=1e-9)  # efficiency
    null_game = restrict(v, pool.null_partner_bits + [pool.null_bit])
    assert np.isfinite(shapley_values(null_game)).all()

    table = run("scripts/shapley_table.py", "--results", str(tmp_path))
    assert "efficiency" in table.stdout and "random_resnet18" in table.stdout


def test_timing_dry_run_writes_report(tmp_path):
    run("scripts/timing.py", "--pool", "tiny", "--n-clean", "20", "--n-attack", "10", "--batch-size", "10",
        "--out", str(tmp_path))
    report = json.loads((tmp_path / "timing.json").read_text())
    for key in ["clean_accuracy", "full_coalition_seconds_per_image", "estimated_gpu_hours", "peak_memory_mb"]:
        assert key in report
    # Every surrogate must pass a gradient back to the image, or its coalitions are silently broken.
    assert report["surrogate_gradient_ok"] == {s.name: True for s in POOLS["tiny"].surrogates}
    assert (tmp_path / "clean_preds.npz").exists()
