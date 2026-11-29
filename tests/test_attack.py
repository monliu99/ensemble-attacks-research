import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ensattack.attack import ensemble_logits, mifgsm
from ensattack.models import Wrapped, freeze

EPS = 16 / 255


def small_net(seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Conv2d(3, 8, 5, stride=4), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 10))
    return freeze(Wrapped(net, input_size=(64, 64), mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)))


@pytest.fixture
def batch():
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (4, 3, 96, 96), generator=g, dtype=torch.uint8).float() / 255
    y = torch.randint(0, 10, (4,), generator=g)
    return x, y


def test_perturbation_stays_inside_eps_ball_and_valid_pixels(batch):
    x, y = batch
    x_adv = mifgsm([small_net(0), small_net(1)], x, y, eps=EPS, steps=10)
    assert (x_adv - x).abs().max() <= EPS + 1e-6
    assert x_adv.min() >= 0 and x_adv.max() <= 1


def test_output_is_quantized_to_the_8bit_grid(batch):
    x, y = batch
    x_adv = mifgsm([small_net(0)], x, y, eps=EPS, steps=10)
    torch.testing.assert_close(x_adv * 255, (x_adv * 255).round(), atol=1e-4, rtol=0)


def test_attack_increases_the_ensemble_loss(batch):
    x, y = batch
    models = [small_net(0), small_net(1)]
    x_adv = mifgsm(models, x, y, eps=EPS, steps=10)
    with torch.no_grad():
        before = F.cross_entropy(ensemble_logits(models, x), y)
        after = F.cross_entropy(ensemble_logits(models, x_adv), y)
    assert after > before


def test_ensemble_uses_the_average_of_logits(batch):
    x, _ = batch
    a, b = small_net(0), small_net(1)
    with torch.no_grad():
        torch.testing.assert_close(ensemble_logits([a, b], x), (a(x) + b(x)) / 2)


def test_two_copies_of_a_model_attack_exactly_like_one(batch):
    x, y = batch
    torch.testing.assert_close(mifgsm([small_net(0), small_net(0)], x, y), mifgsm([small_net(0)], x, y))


def test_attack_is_deterministic(batch):
    x, y = batch
    torch.testing.assert_close(mifgsm([small_net(0)], x, y), mifgsm([small_net(0)], x, y))


def test_attack_leaves_model_weights_untouched(batch):
    x, y = batch
    model = small_net(0)
    before = [p.clone() for p in model.parameters()]
    mifgsm([model], x, y)
    assert all(p.grad is None and torch.equal(p, q) for p, q in zip(model.parameters(), before))
