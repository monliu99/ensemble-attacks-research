"""Model pools and the wrapper that lets every model take the same 299x299 input in [0, 1].

Each wrapper resizes differentiably (bilinear, no antialiasing so the backward pass
also works on Apple's MPS backend) to the model's own input size, then applies the
model's own normalization from its timm pretrained config. Inception-v3 takes 299
natively, so it is not resized.
"""

from dataclasses import dataclass

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

NULL_SEED = 0  # random-init "useless model" weights are fixed by this seed


@dataclass(frozen=True)
class Spec:
    name: str       # short name used in results and figures
    timm_id: str    # timm model name with pretrained tag
    family: str     # cnn / vit / mlp / null
    pretrained: bool = True


@dataclass(frozen=True)
class Pool:
    surrogates: tuple[Spec, ...]
    targets: tuple[Spec, ...]
    null: Spec
    null_partners: tuple[str, ...]  # surrogates in the useless-model subgame

    @property
    def null_bit(self) -> int:
        """The null model's bit sits right after the surrogates' bits."""
        return len(self.surrogates)

    @property
    def null_partner_bits(self) -> list[int]:
        names = [s.name for s in self.surrogates]
        return [names.index(n) for n in self.null_partners]

    def members(self, mask: int) -> list[Spec]:
        everyone = list(self.surrogates) + [self.null]
        return [everyone[i] for i in range(mask.bit_length()) if mask >> i & 1]


POOLS = {
    "full": Pool(
        surrogates=(
            Spec("resnet50", "resnet50.tv_in1k", "cnn"),
            Spec("vgg16", "vgg16.tv_in1k", "cnn"),
            Spec("densenet121", "densenet121.tv_in1k", "cnn"),
            Spec("inception_v3", "inception_v3.tv_in1k", "cnn"),
            Spec("vit_b16", "vit_base_patch16_224.augreg_in21k_ft_in1k", "vit"),
            Spec("deit_s", "deit_small_patch16_224.fb_in1k", "vit"),
            Spec("swin_t", "swin_tiny_patch4_window7_224.ms_in1k", "vit"),
            Spec("mixer_b16", "mixer_b16_224.goog_in21k_ft_in1k", "mlp"),
        ),
        targets=(
            Spec("resnet152", "resnet152.tv_in1k", "cnn"),
            Spec("efficientnet_b0", "efficientnet_b0.ra_in1k", "cnn"),
            Spec("convnext_t", "convnext_tiny.fb_in1k", "cnn"),
            Spec("pit_s", "pit_s_224.in1k", "vit"),
            Spec("beit_b", "beit_base_patch16_224.in22k_ft_in22k_in1k", "vit"),
            Spec("resmlp_s12", "resmlp_12_224.fb_in1k", "mlp"),
        ),
        null=Spec("random_resnet50", "resnet50", "null", pretrained=False),
        null_partners=("resnet50", "inception_v3", "vit_b16", "mixer_b16"),
    ),
    # Small models for laptop tests: same code path, minutes instead of hours.
    "tiny": Pool(
        surrogates=(
            Spec("resnet18", "resnet18.tv_in1k", "cnn"),
            Spec("deit_tiny", "deit_tiny_patch16_224.fb_in1k", "vit"),
            Spec("regnetx_002", "regnetx_002.pycls_in1k", "cnn"),
        ),
        targets=(
            Spec("mobilenetv3_s", "mobilenetv3_small_100.lamb_in1k", "cnn"),
            Spec("efficientnet_b0", "efficientnet_b0.ra_in1k", "cnn"),
        ),
        null=Spec("random_resnet18", "resnet18", "null", pretrained=False),
        null_partners=("resnet18", "deit_tiny"),
    ),
}


# The first eight surrogate bits match the full pool.
POOLS["architecture"] = Pool(
    surrogates=POOLS["full"].surrogates + (
        Spec("resnet18", "resnet18.tv_in1k", "cnn"),
        Spec("resnet34", "resnet34.tv_in1k", "cnn"),
        Spec("resnet101", "resnet101.tv_in1k", "cnn"),
    ),
    targets=POOLS["full"].targets,
    null=POOLS["full"].null,
    null_partners=POOLS["full"].null_partners,
)


# Keep a separate mask namespace so existing architecture and full runs stay valid.
POOLS["controlled_diversity"] = Pool(
    surrogates=tuple(s for s in POOLS["full"].surrogates
                     if s.name in {"resnet50", "vgg16", "densenet121", "vit_b16", "deit_s", "mixer_b16"})
    + (Spec("gmlp_s16", "gmlp_s16_224.ra3_in1k", "mlp"),),
    targets=POOLS["full"].targets,
    null=POOLS["full"].null,
    null_partners=("resnet50", "vit_b16", "mixer_b16"),
)


class Wrapped(nn.Module):
    def __init__(self, model: nn.Module, input_size, mean, std):
        super().__init__()
        self.model = model
        self.input_size = tuple(int(s) for s in input_size)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if tuple(x.shape[-2:]) != self.input_size:
            x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        return self.model((x - self.mean) / self.std)


def freeze(model: nn.Module) -> nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_model(spec: Spec, device) -> Wrapped:
    if spec.pretrained:
        model = timm.create_model(spec.timm_id, pretrained=True)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(NULL_SEED)
            model = timm.create_model(spec.timm_id, pretrained=False)
    cfg = timm.data.resolve_model_data_config(model)
    return freeze(Wrapped(model, cfg["input_size"][1:], cfg["mean"], cfg["std"])).to(device)
