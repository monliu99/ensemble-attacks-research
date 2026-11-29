"""NIPS 2017 Adversarial Learning Development Set: 1,000 ImageNet-compatible 299x299 images.

Labels in images.csv use the 1001-class Inception convention (0 = background),
so the ImageNet class index is TrueLabel - 1. Images stay uint8 until a batch
is used, so all 1,000 fit in ~270 MB.
"""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "targeted-transfer" / "dataset"
CLASS_NAMES = ROOT / "data" / "imagenet_classes.txt"


def load_labels(data_dir: Path = DATA_DIR) -> tuple[list[str], np.ndarray]:
    """Image IDs (sorted, so order is the same on every machine) and 0-based ImageNet labels."""
    with open(Path(data_dir) / "images.csv", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["ImageId"])
    ids = [r["ImageId"] for r in rows]
    labels = np.array([int(r["TrueLabel"]) - 1 for r in rows], dtype=np.int64)
    return ids, labels


def load_images(ids: list[str], data_dir: Path = DATA_DIR) -> torch.Tensor:
    """uint8 tensor [N, 3, 299, 299]."""
    arrays = [np.asarray(Image.open(Path(data_dir) / "images" / f"{i}.png").convert("RGB")) for i in ids]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()


def to_unit(x: torch.Tensor) -> torch.Tensor:
    """uint8 -> float32 in [0, 1] (exactly on the 8-bit grid)."""
    return x.float() / 255.0


def class_names(path: Path = CLASS_NAMES) -> list[str]:
    return Path(path).read_text().splitlines()
