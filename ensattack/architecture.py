"""Predeclared architecture comparisons and paired image-bootstrap summaries."""
from itertools import combinations

import numpy as np

# Equal candidate-set sizes; all subsets avoid choosing a favorable insertion order.
GROUPS = {
    "related_resnet": ("resnet18", "resnet34", "resnet50"),
    "different_cnn": ("resnet50", "vgg16", "densenet121"),
    "cross_family": ("resnet50", "vit_b16", "mixer_b16"),
    # Second related group checks whether a result depends on shallow ResNets.
    "related_deep_resnet": ("resnet34", "resnet50", "resnet101"),
}


def experiment_plan(pool):
    names = [s.name for s in pool.surrogates]
    rows = []
    for group, candidates in GROUPS.items():
        for size in range(1, len(candidates) + 1):
            for subset in combinations(candidates, size):
                indices = sorted(names.index(name) for name in subset)
                rows.append({"group": group, "size": size,
                             "mask": sum(1 << i for i in indices),
                             "members": [names[i] for i in indices]})
    return rows


def bootstrap_means(values, n_boot=2000, seed=0):
    """Means and paired bootstrap replicates for rows sharing clean-correct images.

    Each column is one image. Reuse each draw across all rows, including baselines
    and contrasts. Resampling is conditional on this target's clean-correct subset.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0 or n_boot < 1:
        raise ValueError("need rows of clean-correct images and positive n_boot")
    rng = np.random.default_rng(seed)
    samples = np.empty((n_boot, len(values)))
    # Bounded memory even with 1,000 images and thousands of resamples.
    for start in range(0, n_boot, 100):
        count = min(100, n_boot - start)
        indices = rng.integers(values.shape[1], size=(count, values.shape[1]))
        samples[start:start + count] = values[:, indices].mean(axis=-1).T
    return values.mean(axis=1), samples
