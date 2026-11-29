import pytest
import torch
import torch.nn as nn

from ensattack.models import POOLS, Wrapped, freeze, load_model


class Probe(nn.Module):
    """Records what the wrapped network receives."""

    def forward(self, x):
        self.seen = x.detach().clone()
        return x.flatten(1)[:, :10]


def test_wrapper_resizes_to_model_input_and_applies_its_normalization():
    probe = Probe()
    w = Wrapped(probe, input_size=(224, 224), mean=(0.2, 0.4, 0.6), std=(0.5, 0.5, 0.5))
    x = torch.tensor([0.2, 0.4, 0.6]).view(1, 3, 1, 1).expand(2, 3, 299, 299)
    w(x)
    assert probe.seen.shape == (2, 3, 224, 224)
    torch.testing.assert_close(probe.seen, torch.zeros_like(probe.seen), atol=1e-6, rtol=0)


def test_wrapper_skips_resizing_when_sizes_already_match():
    probe = Probe()
    w = Wrapped(probe, input_size=(299, 299), mean=(0.5,) * 3, std=(0.5,) * 3)
    x = torch.rand(1, 3, 299, 299)
    w(x)
    torch.testing.assert_close(probe.seen, (x - 0.5) / 0.5)


def test_wrapper_passes_gradients_to_the_input():
    w = Wrapped(nn.Sequential(nn.Flatten(), nn.LazyLinear(10)), input_size=(32, 32), mean=(0.5,) * 3, std=(0.5,) * 3)
    x = torch.rand(1, 3, 299, 299, requires_grad=True)
    w(x).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_freeze_puts_model_in_eval_mode_without_parameter_gradients():
    m = freeze(nn.Sequential(nn.Linear(3, 3), nn.Dropout()))
    assert not m.training
    assert not any(p.requires_grad for p in m.parameters())


@pytest.mark.parametrize("pool", ["full", "tiny"])
def test_pools_keep_targets_out_of_the_surrogates(pool):
    p = POOLS[pool]
    surrogate_ids = {s.timm_id for s in p.surrogates}
    assert surrogate_ids.isdisjoint({t.timm_id for t in p.targets})
    assert set(p.null_partners) <= {s.name for s in p.surrogates}
    assert not p.null.pretrained


def test_full_pool_matches_the_proposal():
    p = POOLS["full"]
    families = [s.family for s in p.surrogates]
    assert len(p.surrogates) == 8 and families.count("cnn") == 4 and families.count("vit") == 3 and families.count("mlp") == 1
    assert len(p.targets) == 6
    assert p.null_bit == 8 and len(p.null_partners) == 4


def test_null_model_is_random_but_reproducible():
    spec = POOLS["tiny"].null
    a, b = load_model(spec, "cpu"), load_model(spec, "cpu")
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.equal(p, q)
    assert not a.training
