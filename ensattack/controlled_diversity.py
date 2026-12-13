"""Compare two- and three-family triples with one target-family surrogate fixed."""
from itertools import combinations, product

import numpy as np

from .architecture import bootstrap_means
from .coalitions import to_mask
from .results import coalition_path, load_npz

POOL = "controlled_diversity"
# The six-triple retrospective comparison uses only models in the original pool.
PILOT = {"resnet50", "vgg16", "vit_b16", "deit_s", "mixer_b16"}


def experiment_plan(pool, *, existing_mlp=False):
    """Return (target family, anchor) -> (same-family A, same-family B, mixed) masks."""
    families = {"cnn": [], "vit": [], "mlp": []}
    for i, spec in enumerate(pool.surrogates):
        if not existing_mlp or spec.name in PILOT:
            families[spec.family].append(i)
    plan = {}
    for family, anchors in families.items():
        if existing_mlp and family != "mlp":
            continue
        a, b = [indices for f, indices in families.items() if f != family]
        if not anchors or min(len(a), len(b)) < 2:
            raise ValueError(f"insufficient models for {family} comparison")
        for anchor in anchors:
            plan[family, pool.surrogates[anchor].name] = tuple(
                [to_mask((anchor, i, j)) for i, j in pairs]
                for pairs in (combinations(a, 2), combinations(b, 2), product(a, b))
            )
    return plan


def unique_masks(plan):
    return sorted({mask for groups in plan.values() for group in groups for mask in group})


def load_predictions(directory, pool_name, pool, plan):
    """Check the experiment identity before comparing results from different files."""
    meta, clean = load_npz(directory / "clean_preds.npz")
    targets = [t.name for t in pool.targets]
    labels = clean["labels"]
    n = len(labels)
    shape = (len(targets), n)
    if (meta["pool"] != pool_name or meta["targets"] != targets or meta["n_images"] != n
            or meta["surrogates"] != [s.name for s in pool.surrogates] + [pool.null.name]
            or clean["target_preds"].shape != shape or labels.shape != (n,)):
        raise ValueError("incompatible clean predictions")
    runs = {}
    for mask in unique_masks(plan):
        path = coalition_path(directory, mask)
        run, arrays = load_npz(path)
        expected = dict(pool=pool_name, targets=targets, n_images=n, mask=mask,
                        members=[s.name for s in pool.members(mask)], eps=16/255, steps=10, mu=1.)
        if any(run.get(k) != v for k, v in expected.items()) or arrays["preds"].shape != shape:
            raise ValueError(f"incompatible predictions or settings in {path}")
        runs[mask] = arrays["preds"]
    return labels, clean["target_preds"], runs


def analyze(pool, plan, labels, clean, runs, n_boot=2000, seed=0):
    """Compute paired differences per anchor and averaged across anchors per target."""
    summaries, details = [], []
    for t, target in enumerate(pool.targets):
        anchors = {name: groups for (family, name), groups in plan.items() if family == target.family}
        if not anchors:
            continue
        ok = clean[t] == labels
        if not ok.any():
            raise ValueError(f"no clean-correct images for {target.name}")
        info = dict(target=target.name, target_family=target.family, n_clean_correct=int(ok.sum()))
        outcomes = {m: preds[t, ok] != labels[ok] for m, preds in runs.items()}
        scores = {}
        for anchor, groups in anchors.items():
            # A 3-model family has three same-family pairs, a 2-model family only one.
            # Give each family half the weight to match the mixed condition's exposure.
            a, b, mixed = [np.mean([outcomes[m] for m in masks], axis=0) for masks in groups]
            scores[anchor] = np.stack([(a + b) / 2, mixed])
            for condition, masks in zip(("two", "two", "three"), groups):
                weight = (0.5 if condition == "two" else 1.) / len(masks)
                for m in masks:
                    details.append(dict(**info, anchor=anchor, families=condition, mask=m,
                                        members="+".join(s.name for s in pool.members(m)),
                                        weight_within_condition=weight, fooling_rate=outcomes[m].mean()))

        # Average on each image before bootstrapping. Shared triples and anchors
        # evaluated on the same images are not independent observations.
        if len(scores) > 1:
            scores["overall"] = np.mean(list(scores.values()), axis=0)
        differences = np.stack([high - low for low, high in scores.values()])
        gains, draws = bootstrap_means(differences, n_boot, seed)
        intervals = np.quantile(draws, [.025, .975], axis=0).T
        for (anchor, (low, high)), gain, (lo, hi) in zip(scores.items(), gains, intervals):
            summaries.append(dict(**info, anchor=anchor, two_family_fr=low.mean(),
                                  three_family_fr=high.mean(), gain=gain, ci_low=lo, ci_high=hi))
    return summaries, details
