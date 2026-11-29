"""Predictions, fooling rates, and the game tables v_t(S) that Shapley values are computed from."""

import numpy as np
import torch

from .data import to_unit


@torch.no_grad()
def predict(model, images_u8: torch.Tensor, device, batch_size: int) -> np.ndarray:
    """Top-1 predictions (int16) for uint8 images [N, 3, H, W]."""
    out = []
    for start in range(0, len(images_u8), batch_size):
        x = to_unit(images_u8[start:start + batch_size]).to(device)
        out.append(model(x).argmax(1).cpu())
    return torch.cat(out).numpy().astype(np.int16)


def fooling_rate(clean_pred: np.ndarray, adv_pred: np.ndarray, labels: np.ndarray) -> float:
    """Share of images the target gets right when clean but wrong after the attack."""
    correct = clean_pred == labels
    if not correct.any():
        raise ValueError("the target classifies no image correctly when clean, so its fooling rate is undefined")
    return float(np.mean(adv_pred[correct] != labels[correct]))


def game_tables(clean: np.ndarray, runs: dict, labels: np.ndarray, n_bits: int) -> np.ndarray:
    """v[t, mask] = fooling rate on target t of the attack crafted on coalition `mask`.

    clean: [T, N] clean predictions; runs: {mask: [T, N] adversarial predictions}.
    The empty coalition is no attack, so it fools nothing: v[:, 0] = 0. Coalitions
    that were never run are NaN.
    """
    v = np.full((clean.shape[0], 2**n_bits), np.nan)
    v[:, 0] = 0.0
    for mask, adv in runs.items():
        v[:, mask] = [fooling_rate(clean[t], adv[t], labels) for t in range(clean.shape[0])]
    return v
