"""Result files: one .npz per coalition plus clean_preds.npz, each with a JSON metadata field.

Writes go to a temp file in the same folder and are then renamed, so a job that is
killed mid-write never leaves a half-written file that a resumed run would skip.
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np


def save_npz_atomic(path, meta: dict, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, meta=np.array(json.dumps(meta)), **arrays)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def load_npz(path) -> tuple[dict, dict]:
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in z.files if k != "meta"}
    return meta, arrays


def coalition_path(results_dir, mask: int) -> Path:
    return Path(results_dir) / "coalitions" / f"{mask:03d}.npz"


def load_runs(results_dir) -> dict:
    """{mask: [T, N] adversarial predictions} for every finished coalition."""
    runs = {}
    for p in sorted((Path(results_dir) / "coalitions").glob("*.npz")):
        meta, arrays = load_npz(p)
        runs[meta["mask"]] = arrays["preds"]
    return runs


def finished_masks(results_dir, masks, settings: dict) -> set:
    """Masks whose result file exists and was made with these settings (pool, n_images, eps, ...).

    A file made with different settings (e.g., left over from a 20-image test) raises instead of
    being silently counted as done.
    """
    done, stale = set(), []
    for m in masks:
        path = coalition_path(results_dir, m)
        if not path.exists():
            continue
        meta, _ = load_npz(path)
        if all(meta.get(k) == v for k, v in settings.items()):
            done.add(m)
        else:
            stale.append(path.name)
    if stale:
        raise ValueError(f"result files made with different settings than {settings}: {stale[:10]} "
                         f"(move them away or use a different --out)")
    return done
