"""Compare the two-view optimization directly with two individual mask calls."""

import pytest
import torch
from torch import nn

from concord.model.augment import FeatureDropAugment, MaskNonZerosAugment, _augment_views


@pytest.mark.parametrize(
    "p,q", [(0.4, 0.3), (0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (0.75, 0.77)]
)
@pytest.mark.parametrize("layout", ["c", "f", "strided", "empty", "signed", "custom_value"])
def test_paired_masks_match_including_rng_and_signed_zeros(p, q, layout):
    x = torch.tensor([[0.0, -0.0, 0.0, -2.0], [0.0, 0.0, 0.0, 0.0], [0.125, -0.375, 0.0, 1.5]])
    if layout == "f":
        x = x.T.contiguous().T
    elif layout == "strided":
        x = x.repeat(1, 2)[:, ::2]
    elif layout == "empty":
        x.zero_()
    elif layout == "signed":
        x = torch.randn(37, 201)
        x[x.abs() < 1.8] = 0.0
    original = x.clone()
    mask = MaskNonZerosAugment(p, mask_value=-0.5 if layout == "custom_value" else 0.0)
    module = nn.Sequential(mask, FeatureDropAugment(q))
    torch.manual_seed(83)
    expected = module(x), module(x)
    after = torch.get_rng_state()
    torch.manual_seed(83)
    views = _augment_views(module, x)
    assert torch.equal(torch.get_rng_state(), after)
    assert torch.equal(x.view(torch.int32), original.view(torch.int32))
    assert views[0].data_ptr() != views[1].data_ptr()
    for value, control in zip(views, expected):
        assert torch.equal(value.view(torch.int32), control.view(torch.int32))
        assert value.stride() == control.stride()


def test_hooks_and_evaluation_keep_normal_forward_calls():
    x = torch.ones(6, 20)
    module = nn.Sequential(MaskNonZerosAugment(0.4), FeatureDropAugment(0.3))
    calls = []
    hook = module[0].register_forward_hook(lambda *args: calls.append(True))
    _augment_views(module, x)
    hook.remove()
    assert calls == [True, True]
    before = torch.get_rng_state()
    first, second = _augment_views(module.eval(), x)
    assert first is second is x
    assert torch.equal(before, torch.get_rng_state())


def test_custom_sequential_keeps_its_forward_behavior():
    class Other(nn.Sequential):
        def forward(self, x):
            return x + 3

    x = torch.zeros(4, 7)
    module = Other(MaskNonZerosAugment(1.0), FeatureDropAugment(1.0))
    first, second = _augment_views(module, x)
    assert torch.equal(first, x + 3) and torch.equal(second, first)


def test_global_forward_hooks_are_not_bypassed():
    x = torch.ones(6, 20)
    module = nn.Sequential(MaskNonZerosAugment(0.4), FeatureDropAugment(0.3))
    calls = []
    with nn.modules.module.register_module_forward_hook(lambda m, *args: calls.append(m)):
        _augment_views(module, x)
    assert calls == [module[0], module[1], module] * 2


@pytest.mark.parametrize("preload", [True, False])
def test_fast_masks_only_for_training_on_preloaded_batches(monkeypatch, preload):
    from concord.model import augment
    from .synthetic import cells, small_model

    calls = []
    original = augment._masked_pair

    def record(*args):
        calls.append(args[0].shape)
        return original(*args)

    monkeypatch.setattr(augment, "_masked_pair", record)
    model = small_model(cells(), preload_dense=preload, n_epochs=1, num_workers=0)
    model.fit_transform(save_model=False)
    assert len(calls) == (8 if preload else 0)
