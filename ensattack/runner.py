"""Shared steps for the scripts: device handling, clean predictions, attacking and scoring."""

import platform
import time

import numpy as np
import timm
import torch

from .attack import mifgsm
from .coalitions import all_masks, null_masks
from .data import load_images, load_labels, to_unit
from .evaluate import predict
from .models import Pool, load_model
from .results import save_npz_atomic


def pick_device(name: str = "auto") -> torch.device:
    """CUDA if available, else CPU. Apple's MPS is skipped on purpose: on an M1 it ran the
    ViT attack ~24x slower than the CPU (pass --device mps to use it anyway)."""
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def peak_memory_mb(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return None


def environment(device) -> dict:
    name = torch.cuda.get_device_name() if device.type == "cuda" else platform.processor() or device.type
    return {"device": str(device), "device_name": name, "torch": torch.__version__, "timm": timm.__version__}


def load_subset(n_images: int):
    """The first n images (sorted by ID, so the same subset everywhere)."""
    ids, labels = load_labels()
    ids, labels = ids[:n_images], labels[:n_images]
    return ids, labels, load_images(ids)


def select_masks(pool: Pool, game: str) -> list[int]:
    main = all_masks(len(pool.surrogates))
    null = null_masks(pool.null_partner_bits, pool.null_bit)
    return {"main": main, "null": null, "all": main + null}[game]


def clean_predictions(pool: Pool, images, device, batch_size: int) -> dict:
    """Clean top-1 predictions of every target, surrogate and the null model, one model in memory at a time."""
    out = {}
    for group, specs in [("target_preds", pool.targets), ("surrogate_preds", pool.surrogates + (pool.null,))]:
        rows = []
        for spec in specs:
            model = load_model(spec, device)
            rows.append(predict(model, images, device, batch_size))
            del model
        out[group] = np.stack(rows)
    return out


def attack_and_score(surrogates, targets, images, labels, device, batch_size: int,
                     eps: float, steps: int, mu: float) -> np.ndarray:
    """Craft the coalition's adversarial images batch by batch; return target predictions [T, N] (int16)."""
    preds = [[] for _ in targets]
    for start in range(0, len(images), batch_size):
        x = to_unit(images[start:start + batch_size]).to(device)
        y = torch.as_tensor(labels[start:start + batch_size], device=device)
        x_adv = mifgsm(surrogates, x, y, eps=eps, steps=steps, mu=mu)
        with torch.no_grad():
            for t, target in enumerate(targets):
                preds[t].append(target(x_adv).argmax(1).cpu())
    return np.stack([torch.cat(p).numpy().astype(np.int16) for p in preds])


class Timer:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        sync(self.device)
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync(self.device)
        self.seconds = time.perf_counter() - self.start


def write_clean_preds(out_file, pool_name: str, pool: Pool, ids, labels, images, device, batch_size: int) -> dict:
    """Clean predictions of every model -> clean_preds.npz; returns {model name: clean accuracy}."""
    preds = clean_predictions(pool, images, device, batch_size)
    names = [t.name for t in pool.targets] + [s.name for s in pool.surrogates] + [pool.null.name]
    meta = {"pool": pool_name, "n_images": len(ids), "targets": names[:len(pool.targets)],
            "surrogates": names[len(pool.targets):], **environment(device)}
    save_npz_atomic(out_file, meta, labels=labels, image_ids=np.array(ids), **preds)
    rows = np.vstack([preds["target_preds"], preds["surrogate_preds"]])
    accuracy = {name: float(np.mean(row == labels)) for name, row in zip(names, rows)}
    for name, acc in accuracy.items():
        print(f"clean accuracy {name:>18}: {acc:.3f}", flush=True)
    return accuracy
