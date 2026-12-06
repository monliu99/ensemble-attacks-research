import numpy as np

from ensattack.architecture import GROUPS, bootstrap_means, experiment_plan
from ensattack.models import POOLS


def test_design_is_matched_and_keeps_targets_held_out():
    pool = POOLS['architecture']
    plan = experiment_plan(pool)
    assert len(POOLS['full'].surrogates) == 8
    assert pool.surrogates[:8] == POOLS['full'].surrogates
    assert {s.timm_id for s in pool.surrogates}.isdisjoint(t.timm_id for t in pool.targets)
    for group in GROUPS:
        for size, count in ((1, 3), (2, 3), (3, 1)):
            rows = [r for r in plan if r['group'] == group and r['size'] == size]
            assert len(rows) == count
            assert all(len(pool.members(r['mask'])) == size for r in rows)


def test_bootstrap_preserves_pairing_and_constant_difference():
    x = np.array([[0., 1., 0., 1.], [1., 2., 1., 2.]])
    mean, draws = bootstrap_means(x, 105, seed=42)
    np.testing.assert_allclose(mean, [.5, 1.5])
    np.testing.assert_allclose(draws[:, 1] - draws[:, 0], 1.)
    np.testing.assert_array_equal(draws, bootstrap_means(x, 105, seed=42)[1])


def test_analysis_outputs_and_rejects_mixed_settings(tmp_path):
    import csv
    import os
    from pathlib import Path
    import subprocess
    import sys

    from ensattack.results import coalition_path, load_npz, save_npz_atomic

    pool = POOLS['architecture']
    targets = [s.name for s in pool.targets]
    labels = np.array([0, 1, 2, 3])
    clean = np.tile(labels, (len(targets), 1))
    save_npz_atomic(tmp_path / 'clean_preds.npz', {'pool': 'architecture', 'targets': targets},
                    labels=labels, target_preds=clean)
    masks = {r['mask'] for r in experiment_plan(pool)}
    for mask in masks:
        preds = clean.copy()
        preds[:, :mask.bit_count()] = 99
        save_npz_atomic(coalition_path(tmp_path, mask),
                        dict(pool='architecture', targets=targets, n_images=4, mask=mask,
                             members=[s.name for s in pool.members(mask)],
                             eps=16/255, steps=10, mu=1.), preds=preds)
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, str(root / 'scripts/analyze_architecture.py'),
               '--results', str(tmp_path), '--n-bootstrap', '105', '--plot']
    env = {**os.environ, 'MPLCONFIGDIR': str(tmp_path / 'mpl')}
    subprocess.run(command, check=True, capture_output=True, text=True, env=env)
    with (tmp_path / 'architecture_summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 * 4 * 3
    for row in rows:
        assert float(row['fooling_rate']) == int(row['size']) / 4
        assert float(row['mean_standalone']) == .25
    assert (tmp_path / 'architecture.png').stat().st_size > 0
    path = coalition_path(tmp_path, min(masks))
    meta, arrays = load_npz(path)
    meta['steps'] = 9
    save_npz_atomic(path, meta, **arrays)
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    assert result.returncode != 0
    assert 'mixed attack settings' in result.stderr


def test_wrapper_uses_shared_runner_and_separate_results(monkeypatch, tmp_path):
    import importlib.util
    from pathlib import Path
    import sys

    import pytest

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('run_architecture', root / 'scripts/run_architecture.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    commands = []
    monkeypatch.setattr(module.subprocess, 'run', lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr(sys, 'argv', ['run_architecture', '--out', str(tmp_path), '--chunk', '1', '--n-chunks', '4'])
    module.main()
    command = commands[0]
    assert command[1] == str(root / 'scripts/run_coalitions.py')
    assert command[command.index('--pool') + 1] == 'architecture'
    assert '--load-per-coalition' in command
    monkeypatch.setattr(sys, 'argv', ['run_architecture', '--out', str(root / 'results'), '--clean-only'])
    with pytest.raises(SystemExit):
        module.main()
    assert len(commands) == 1
