"""Check the order of negative logits against the original mask implementation."""

import math

import pytest
import torch
from torch.nn import functional as F

from concord.model.loss import NTXent_general


def masked_loss(left, right, temperature, beta):
    batch = left.size(0)
    z = F.normalize(torch.cat([left, right]), dim=1)
    scores = z @ z.T / temperature
    rows = torch.arange(2 * batch)
    pos = (rows + batch) % (2 * batch)
    negatives = torch.ones_like(scores, dtype=torch.bool)
    negatives.fill_diagonal_(False)
    negatives[rows, pos] = False
    values = scores[negatives].view(2 * batch, -1)
    normalizer = torch.logsumexp(beta * values, 1, keepdim=True) - math.log(values.size(1))
    scores[negatives] = ((beta + 1) * values - normalizer).reshape(-1)
    scores.fill_diagonal_(float("-inf"))
    return F.cross_entropy(scores, pos)


@pytest.mark.parametrize("size", [2, 3, 7, 32, 63, 256, 257])
@pytest.mark.parametrize("beta", [0.1, 1.0, 1.75])
@pytest.mark.parametrize("second_grad", [False, True])
def test_loss_and_gradients_match_mask_bytes(size, beta, second_grad):
    torch.manual_seed(size)
    left, right = (torch.randn(17, size).t() for _ in range(2))
    left[0] = 0
    right[-1] = left[-1]
    if size > 3:
        right[1] = right[2]
    left.requires_grad_()
    right.requires_grad_(second_grad)
    inputs = (left, right) if second_grad else (left,)
    rng = torch.get_rng_state()
    expected = masked_loss(left, right, 0.4, beta)
    actual = NTXent_general(temperature=0.4, beta=beta)(left, right)
    ref = (expected, *torch.autograd.grad(expected, inputs))
    trial = (actual, *torch.autograd.grad(actual, inputs))
    for a, b in zip(trial, ref):
        assert torch.isfinite(a).all()
        assert a.detach().numpy().tobytes() == b.detach().numpy().tobytes()
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_torchscript_preserves_dynamic_batch_sizes(dtype):
    objective = NTXent_general(temperature=0.4, beta=1.0)
    scripted = torch.jit.script(objective)
    torch.manual_seed(89)
    for size in (2, 7, 32):
        left, right = torch.randn(2, size, 9, dtype=dtype)
        torch.testing.assert_close(scripted(left, right), objective(left, right), rtol=0, atol=0)
