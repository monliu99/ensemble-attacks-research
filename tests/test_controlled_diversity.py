import csv
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import timm

from ensattack.controlled_diversity import POOL, experiment_plan, load_predictions, unique_masks
from ensattack.models import POOLS
from ensattack.results import coalition_path, load_npz, save_npz_atomic
from scripts import analyze_controlled_diversity as analysis
from scripts import run_controlled_diversity as runner

POOL_SPEC = POOLS[POOL]


def test_plan_matches_family_and_balances_every_member():
    plan = experiment_plan(POOL_SPEC)
    assert len(unique_masks(plan)) == 34
    assert Counter(f for f, _ in plan) == {"cnn": 3, "vit": 2, "mlp": 2}
    assert timm.get_pretrained_cfg(POOL_SPEC.surrogates[-1].timm_id).num_classes == 1000
    for (family, anchor), groups in plan.items():
        assert list(map(len, groups)) == ([1, 1, 4] if family == "cnn" else [3, 1, 6])
        low, high = Counter(), Counter()
        for masks, weights, mass in zip(groups, [low, low, high], [1, 1, 2]):
            for mask in masks:
                members = POOL_SPEC.members(mask)
                assert len(members) == 3
                assert [s.name for s in members if s.family == family] == [anchor]
                assert len({s.family for s in members}) == (2 if weights is low else 3)
                for member in members:
                    weights[member.name] += Fraction(mass, 2 * len(masks))
        assert low == high


def test_existing_mlp_uses_original_masks_and_one_anchor():
    pool = POOLS["full"]
    plan = experiment_plan(pool, existing_mlp=True)
    assert list(plan) == [("mlp", "mixer_b16")]
    assert unique_masks(plan) == [131, 145, 146, 161, 162, 176]


def test_runner_isolated_plan(monkeypatch, tmp_path, capsys):
    commands = []
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **kw: commands.append(cmd))
    monkeypatch.setattr(sys, "argv", ["run", "--list"])
    runner.main()
    assert "34 unique triples" in capsys.readouterr().out
    for path in ("results", "results/architecture"):
        monkeypatch.setattr(sys, "argv", ["run", "--clean-only", "--out", str(runner.ROOT / path)])
        with pytest.raises(SystemExit):
            runner.main()
    assert not commands
    monkeypatch.setattr(sys, "argv", ["run", "--out", str(tmp_path), "--chunk", "1", "--n-chunks", "2"])
    runner.main()
    cmd, = commands
    assert Path(cmd[1]).name == "run_coalitions.py"
    assert cmd[cmd.index("--pool") + 1] == POOL
    assert "--load-per-coalition" in cmd
    assert list(map(int, cmd[cmd.index("--masks") + 1].split(","))) == unique_masks(experiment_plan(POOL_SPEC))


def test_analysis_and_validation(tmp_path, monkeypatch):
    plan = experiment_plan(POOL_SPEC)
    targets = [s.name for s in POOL_SPEC.targets]
    clean = np.zeros((len(targets), 5), dtype=int)
    clean[:, -1] = 1  # excluded on all targets
    common = dict(pool=POOL, n_images=5, targets=targets)
    names = [s.name for s in POOL_SPEC.surrogates] + [POOL_SPEC.null.name]
    save_npz_atomic(tmp_path / "clean_preds.npz", dict(**common, surrogates=names),
                    labels=np.zeros(5, dtype=int), target_preds=clean)
    with pytest.raises(FileNotFoundError):
        load_predictions(tmp_path, POOL, POOL_SPEC, plan)
    for mask in unique_masks(plan):
        members = POOL_SPEC.members(mask)
        meta = dict(**common, mask=mask, members=[s.name for s in members],
                    eps=16/255, steps=10, mu=1.)
        preds = np.zeros_like(clean)
        # Mixed triples fool 3/4. Two-family triples with two CNNs fool
        # 2/4, and the rest fool none. A raw mean would fail on ViT and MLP.
        if len({s.family for s in members}) == 3:
            preds[:, :3] = 1
        elif sum(s.family == "cnn" for s in members) == 2:
            preds[:, :2] = 1
        save_npz_atomic(coalition_path(tmp_path, mask), meta, preds=preds)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setattr(sys, "argv", ["analyze", "--results", str(tmp_path), "--plot", "--n-bootstrap", "110"])
    analysis.main()
    with (tmp_path / "diversity_summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 21
    assert sum(row["anchor"] == "overall" for row in rows) == 6
    for row in rows:
        assert row["n_clean_correct"] == "4"
        assert float(row["three_family_fr"]) == .75
        assert float(row["gain"]) == (.75 if row["target_family"] == "cnn" else .5)
    assert (tmp_path / "diversity.png").stat().st_size > 0
    with (tmp_path / "diversity_ensembles.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 114
    path = coalition_path(tmp_path, mask)
    meta, arrays = load_npz(path)
    meta["steps"] = 9
    save_npz_atomic(path, meta, **arrays)
    with pytest.raises(ValueError, match="incompatible predictions"):
        load_predictions(tmp_path, POOL, POOL_SPEC, plan)


def test_shared_pipeline_resume_with_synthetic_images(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    import torch
    from ensattack import runner as shared
    from scripts import run_coalitions

    class ToyModel(torch.nn.Module):
        def forward(self, x):
            score = x.mean((1, 2, 3))
            return torch.stack((score, 1 - score), dim=1)

    def subset(n):
        return list(map(str, range(n))), np.zeros(n, dtype=int), torch.full((n, 3, 8, 8), 136, dtype=torch.uint8)

    def invoke(cmd, check):
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", cmd[1:])
            run_coalitions.main()

    monkeypatch.setattr(run_coalitions, "load_subset", subset)
    monkeypatch.setattr(run_coalitions, "load_model", lambda *args: ToyModel())
    monkeypatch.setattr(shared, "load_model", lambda *args: ToyModel())
    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(run=invoke))
    prefix = ["run", "--out", str(tmp_path), "--n-images", "4", "--device", "cpu"]
    for extra in [["--clean-only"], ["--n-chunks", "2"], ["--n-chunks", "2", "--chunk", "1"], []]:
        monkeypatch.setattr(sys, "argv", prefix + extra)
        runner.main()
    assert "skipped 34 already done" in capsys.readouterr().out
    plan = experiment_plan(POOL_SPEC)
    preds = load_predictions(tmp_path, POOL, POOL_SPEC, plan)
    rows, _ = analysis.analyze(POOL_SPEC, plan, *preds, n_boot=10)
    assert len(rows) == 21 and all(row["gain"] == 0 for row in rows)
