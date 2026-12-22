

import torch
from torch import nn
from torch.nn import functional as F
import math
    

class NTXent_general(nn.Module):
    """Contrastive loss for two matched views of at least two cells.

    `temperature` scales cosine similarities. Positive `beta` increases the
    weight of hard negatives. Zero uses the ordinary NT-Xent objective.
    CONCORD's high-level defaults differ from this low-level constructor.
    """
    def __init__(self, temperature=0.5, beta=0.0):
        super().__init__()
        self.T, self.beta = temperature, beta

    def _weight_negatives(self, values):
        # Keep the original reduction order over the 2B - 2 negative columns.
        log_normalizer = (torch.logsumexp(self.beta * values, 1, keepdim=True)
                          - math.log(values.size(1)))
        return (self.beta + 1) * values - log_normalizer

    def forward(self, z_i, z_j):
        """Return a scalar loss for matching `z_i` and `z_j` rows.

        Args:
            z_i (torch.Tensor): Embeddings for the first view.
            z_j (torch.Tensor): Embeddings for the second view in the same cell order.

        Returns:
            torch.Tensor: Mean contrastive loss over the two directions.
        """
        B = z_i.size(0)
        if B < 2:
            raise ValueError("Contrastive loss requires at least two cells in a batch.")
        z = F.normalize(torch.cat([z_i, z_j], dim=0), dim=1)     # 2B × d
        logits = z @ z.T / self.T                                # 2B × 2B
        pos_idx = (torch.arange(2*B, device=z.device) + B) % (2*B)

        # -------- hard-negative weighting --------
        if self.beta > 0:
            if logits.device.type == "cpu" and logits.dtype == torch.float32:
                # Split each axis into (view, cell). In both views of a row,
                # skipping its own cell excludes exactly the diagonal and its
                # positive. Expand a single B x (B-1) index without copying it.
                cols = torch.arange(B - 1, device=z.device)
                cols = cols + (cols >= torch.arange(B, device=z.device)[:, None])
                indices = cols[None, :, None, :].expand(2, B, 2, B - 1)
                scores = logits.reshape(2, B, 2, B)
                neg_logits = scores.gather(3, indices).reshape(2 * B, -1)
                weighted = self._weight_negatives(neg_logits)
                logits = scores.scatter(3, indices, weighted.reshape_as(indices)).reshape_as(logits)
            else:
                neg_mask = torch.ones_like(logits, dtype=torch.bool)
                neg_mask.fill_diagonal_(False)
                neg_mask[torch.arange(2*B, device=z.device), pos_idx] = False
                neg_logits = logits[neg_mask].view(2 * B, -1)
                logits[neg_mask] = self._weight_negatives(neg_logits).reshape(-1)

        # -------- cross-entropy NT-Xent --------
        logits.fill_diagonal_(float('-inf'))
        loss = F.cross_entropy(logits, pos_idx)
        return loss


def importance_penalty_loss(importance_weights, penalty_weight=0.1, norm_type='L1'):
    if penalty_weight == 0:
        return torch.tensor(0.0, device=importance_weights.device)

    input_dim = importance_weights.size(0)
    if norm_type == 'L1':
        base_penalty_weight = 1 / input_dim
        penalty_loss = base_penalty_weight * torch.norm(importance_weights, p=1)
    elif norm_type == 'L2':
        base_penalty_weight = 1 / torch.sqrt(torch.tensor(input_dim, dtype=torch.float32))
        penalty_loss = base_penalty_weight * torch.norm(importance_weights, p=2)
    else:
        raise ValueError(f"Unknown norm_type: {norm_type}")

    return penalty_weight * penalty_loss

