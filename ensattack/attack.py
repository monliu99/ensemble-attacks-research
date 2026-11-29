"""MI-FGSM (Dong et al., 2018) on the averaged logits of an ensemble of surrogates.

Untargeted L-inf attack: T steps of size eps/T along the sign of a momentum-
accumulated, L1-normalized gradient, projected onto the eps-ball and [0, 1].
The result is rounded to the 8-bit grid, as if saved as a PNG; since clean
images and eps = 16/255 are on that grid, rounding never leaves the eps-ball.
"""

import torch
import torch.nn.functional as F


def ensemble_logits(models, x: torch.Tensor) -> torch.Tensor:
    out = 0
    for m in models:
        out = out + m(x)
    return out / len(models)


def mifgsm(models, x: torch.Tensor, y: torch.Tensor, eps: float = 16 / 255,
           steps: int = 10, mu: float = 1.0) -> torch.Tensor:
    alpha = eps / steps
    lo, hi = (x - eps).clamp(0, 1), (x + eps).clamp(0, 1)
    x_adv = x.clone()
    g = torch.zeros_like(x)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(ensemble_logits(models, x_adv), y, reduction="sum")
        (grad,) = torch.autograd.grad(loss, x_adv)
        g = mu * g + grad / grad.abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
        x_adv = torch.max(torch.min(x_adv.detach() + alpha * g.sign(), hi), lo)
    return torch.max(torch.min((x_adv * 255).round() / 255, hi), lo)
