"""Recompute the report's family contrasts from the saved runs without writing results."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ensattack.architecture import bootstrap_means
from ensattack.controlled_diversity import POOL, experiment_plan, load_predictions
from ensattack.models import POOLS
from ensattack.results import coalition_path, load_npz


def contrast(baseline, alternative, n_boot=20000, alpha=.05):
    """Resample per-image differences, keeping each condition on the same draw."""
    diff = alternative - baseline
    _, draws = bootstrap_means(diff[None, :], n_boot, seed=0)
    bounds = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return 100 * np.array([baseline.mean(), alternative.mean(), diff.mean(), *bounds])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results",
                    help="parent directory containing architecture/ and controlled_diversity/")
    root = ap.parse_args().results
    np.set_printoptions(precision=2, floatmode="fixed", suppress=True)
    pool = POOLS[POOL]
    plan = experiment_plan(pool)
    labels, clean, runs = load_predictions(root / POOL, POOL, pool, plan)
    base = root / "architecture"
    meta, original = load_npz(base / "clean_preds.npz")
    controlled = load_npz(root / POOL / "clean_preds.npz")[1]
    for key in ("image_ids", "labels", "target_preds"):
        np.testing.assert_array_equal(original[key], controlled[key])
    assert meta["targets"] == [t.name for t in pool.targets]
    singles = {}
    for name in ("resnet50", "vgg16", "densenet121", "vit_b16", "mixer_b16"):
        mask = 1 << meta["surrogates"].index(name)
        run, arrays = load_npz(coalition_path(base, mask))
        if (run["members"] != [name] or run["targets"] != meta["targets"]
                or run["pool"] != "architecture" or run["n_images"] != len(labels)
                or (run["eps"], run["steps"], run["mu"]) != (16/255, 10, 1.)):
            raise ValueError(f"incompatible standalone run for {name}")
        singles[name] = arrays["preds"]

    print("Target / comparison / baseline (%) / alternative (%) / gain (pp) / lower / upper")
    for t, target in enumerate(pool.targets):
        ok = clean[t] == labels
        outcomes = {m: preds[t, ok] != labels[ok] for m, preds in runs.items()}
        # For Transformer and MLP anchors the first group contains all three
        # CNN pairs. The second contains the MLP pair or the Transformer pair.
        groups = [g for (family, _), g in plan.items() if family == target.family]
        a, b, mixed = [np.mean([outcomes[m] for g in groups for m in g[k]], axis=0)
                       for k in range(3)]
        adjusted = contrast((a + b) / 2, mixed, n_boot=50000, alpha=.05 / len(pool.targets))
        print(target.name, "diversity (Bonferroni)", adjusted)
        if target.family == "cnn":
            continue
        print(target.name, "replace CNN pair", contrast(a, b))
        other = "mixer_b16" if target.family == "vit" else "vit_b16"
        cnn = np.mean([singles[s][t, ok] != labels[ok]
                       for s in ("resnet50", "vgg16", "densenet121")], axis=0)
        single = singles[other][t, ok] != labels[ok]
        print(target.name, other, contrast(cnn, single))


if __name__ == "__main__":
    main()
