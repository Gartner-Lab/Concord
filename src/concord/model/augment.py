
# augment.py
import torch
import torch.nn as nn

class Augmentation(nn.Module):
    """Base class – override __call__ if you need fancier logic."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

# Legacy, to be removed in future versions
class DropoutAugment(Augmentation):
    """Exact behaviour of nn.Dropout (applied to *all* entries)."""
    def __init__(self, p: float):
        super().__init__()
        self.dropout = nn.Dropout(p)

    def forward(self, x):
        return self.dropout(x)

class MaskAugment(Augmentation):
    def __init__(self, p: float):
        super().__init__()
        assert 0.0 <= p <= 1.0
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # no masking during eval / inference
        if not self.training or self.p == 0.0:
            return x

        # keep-prob = 1 – p   →  True means *keep*
        keep_mask = torch.rand_like(x) >= self.p        # boolean
        return x * keep_mask                           # dropped entries = 0


class MaskNonZerosAugment(nn.Module):
    """
    Masks a fraction of non-zero entries (and, optionally, zero entries *if*
    they will change value).
    """
    def __init__(self, p: float,
                 mask_value: float = 0.0):
        super().__init__()
        assert 0.0 <= p <= 1.0
        self.p = p
        self.mask_value = mask_value

        # zero masking is pointless if it doesn't change the tensor
        self._do_zero_masking = (mask_value != 0.0)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x

        out = x.clone()

        # ── 1) mask non-zeros  ───────────────────────────────────────────
        nz_idx = (out != 0).nonzero(as_tuple=False)
        if nz_idx.numel() > 0 and self.p > 0:
            keep_flags = torch.bernoulli(
                torch.full((nz_idx.size(0),), 1 - self.p,
                           device=out.device)
            ).bool()
            drop_idx = nz_idx[~keep_flags]
            out[drop_idx[:, 0], drop_idx[:, 1]] = self.mask_value

        return out


class FeatureDropAugment(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        G = x.size(1)
        keep = torch.rand(G, device=x.device) >= self.p   # 1=keep
        return x * keep.unsqueeze(0)


def _augment_views(augment, x):
    """Share the coordinate scan only for the built-in CPU training masks."""
    if (
        type(augment) is nn.Sequential
        and len(augment) == 2
        and type(augment[0]) is MaskNonZerosAugment
        and type(augment[1]) is FeatureDropAugment
        and x.device.type == "cpu"
        and x.dtype == torch.float32
        and x.ndim == 2
        and x.is_contiguous()
        and not getattr(nn.modules.module, "_global_forward_hooks", None)
        and not getattr(nn.modules.module, "_global_forward_pre_hooks", None)
        and all(
            m.training and not m._forward_hooks and not m._forward_pre_hooks
            and "forward" not in vars(m)
            for m in (augment, augment[0], augment[1])
        )
    ):
        return _masked_pair(x, augment[0], augment[1])
    # Preserve ordinary calls for hooks, custom views, evaluation and accelerators.
    return augment(x), augment(x)


@torch.no_grad()
def _masked_pair(x, element, feature):
    """Draw independently in the original order, including masks for empty columns."""
    source = x.view(-1)
    indices = source.nonzero(as_tuple=True)[0] if element.p > 0 else None
    if indices is not None and indices.numel():
        values = source[indices]
        probabilities = torch.full(values.shape, 1 - element.p, device=x.device)
    else:
        indices = None

    def view():
        out = x.clone()
        if indices is not None:
            keep = torch.bernoulli(probabilities).bool()
            out.view(-1)[indices] = torch.where(keep, values, element.mask_value)
        if feature.p != 0:
            retained = torch.rand(x.size(1), device=x.device) >= feature.p
            out.mul_(retained.unsqueeze(0))
        return out

    return view(), view()
