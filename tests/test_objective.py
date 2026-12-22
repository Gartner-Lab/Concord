import pytest
import torch
from torch import nn
from torch.nn import functional as F

from concord.model.augment import FeatureDropAugment, MaskNonZerosAugment
from concord.model.loss import NTXent_general
from .synthetic import cells, small_model


@pytest.mark.parametrize("element,feature", [(0.4, 0.3), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
@pytest.mark.parametrize("layout", ["dense", "transposed", "all_zero"])
def test_two_views_and_draw_order(element, feature, layout):
    # Include an empty row, a never-observed column and signed fractional values.
    x = torch.tensor([[0.0, 1.0, -2.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.5, 0.0, -0.25, 0.0]])
    if layout == "transposed":
        x = x.T.contiguous().T
    elif layout == "all_zero":
        x.zero_()
    original = x.clone()
    augment = nn.Sequential(MaskNonZerosAugment(element), FeatureDropAugment(feature))
    torch.manual_seed(9)
    views = [augment(x), augment(x)]
    after = torch.get_rng_state()

    # Independent row-major specification, including draws for absent columns.
    torch.manual_seed(9)
    for view in views:
        expected = original.clone()
        occupied = original != 0
        n = int(occupied.sum())
        if element and n:
            expected[occupied] *= torch.bernoulli(torch.full((n,), 1 - element))
        if feature:
            expected[:, torch.rand(x.size(1)) < feature] = 0
        assert torch.equal(view, expected)
    assert torch.equal(after, torch.get_rng_state())
    assert torch.equal(x, original)
    assert torch.equal(augment.eval()(x), original)
    assert torch.equal(after, torch.get_rng_state())


@pytest.mark.parametrize("beta", [0.0, 1.0, 2.0])
def test_ntxent_against_explicit_denominator(beta):
    # Sum over negatives directly instead of using the production logit rewrite.
    torch.manual_seed(19)
    a, b = [torch.randn(5, 3, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    actual = NTXent_general(temperature=0.4, beta=beta)(a, b)
    z = F.normalize(torch.cat((a, b)))
    terms = []
    for i, row in enumerate(z):
        j = (i + len(a)) % len(z)
        scores = (z @ row) / 0.4
        pos = scores[j].exp()
        neg = scores[[k for k in range(len(z)) if k not in (i, j)]]
        weights = (neg * beta).softmax(0) * len(neg)
        terms.append(-torch.log(pos / (pos + (weights * neg.exp()).sum())))
    expected = torch.stack(terms).mean()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    actual_grad = torch.autograd.grad(actual, (a, b))
    expected_grad = torch.autograd.grad(expected, (a, b))
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)


def test_custom_views_and_gradient_boundary():
    class Views(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, inputs):
            self.calls += 1
            return inputs * self.calls

    model = small_model(cells())
    model.init_model()
    model.init_dataloader()
    model.init_trainer()
    trainer = model.trainer
    trainer.augment = Views()
    observed = []

    def capture(layer, args, result):
        observed.append((args[0], result.requires_grad))

    model.model.encoder[0].register_forward_hook(capture)
    x = torch.from_numpy(model.adata.X[:8])
    loss = trainer.forward_pass(x, None, None)[0]
    loss.backward()
    assert trainer.augment.calls == len(observed) == 2
    assert torch.equal(observed[0][0], x) and observed[0][1]
    assert torch.equal(observed[1][0], 2 * x) and not observed[1][1]
    assert model.model.encoder[0].weight.grad.norm() > 0
