"""Build independent dense CPU views directly from sparse float32 batches."""

import operator

import numpy as np
import torch
from torch import nn


__all__ = ["CompactBatch", "CompactMask"]


class CompactBatch:
    """Represent one sparse batch using float32 values and integer coordinates.

    Repeated coordinates accumulate in input order. Explicit zeros and entries
    that cancel do not consume an element draw. The batch owns its data.

    Args:
        row (array): Zero-based cell coordinates.
        column (array): Zero-based feature coordinates.
        values (array): Finite float32 values in accumulation order.
        shape (tuple): Batch size and full feature count.
        column_major (bool): Match the layout of a CSC batch when True.
    """

    __slots__ = ("shape", "column_major", "locations", "columns", "values")

    def __init__(self, row, column, values, shape, *, column_major=False):
        if len(shape) != 2 or any(isinstance(n, (bool, np.bool_)) for n in shape):
            raise ValueError("Need a matrix shape")
        n, g = map(operator.index, shape)
        if n < 0 or g <= 0 or max(n, g, n * g) > np.iinfo(np.int64).max:
            raise ValueError("Invalid matrix dimensions")
        self.shape = (n, g)
        self.column_major = bool(column_major)
        row, col, x = map(np.asarray, (row, column, values))
        if (
            row.ndim != 1
            or col.shape != row.shape
            or x.shape != row.shape
            or row.dtype.kind not in "iu"
            or col.dtype.kind not in "iu"
            or x.dtype != np.float32
        ):
            raise ValueError(
                "Expected aligned, one-dimensional integer indices and float32 values"
            )
        if row.size and (row.min() < 0 or row.max() >= n or col.min() < 0 or col.max() >= g):
            raise ValueError("Coordinate outside input")
        if not np.isfinite(x).all():
            raise ValueError("Non-finite sparse input")
        col = np.ascontiguousarray(col, dtype=np.int64)
        flat = row.astype(np.int64, copy=False) * g + col
        if len(flat) > 1 and (flat[:-1] >= flat[1:]).any():
            # Stable sorting retains input order within each coordinate. A generic
            # sparse sum or segmented reduction can change cancellation rounding.
            order = np.argsort(flat, kind="stable")
            flat = flat[order]
            change = np.r_[True, flat[1:] != flat[:-1]]
            groups = np.cumsum(change, dtype=np.int64) - 1
            values = np.zeros(int(groups[-1]) + 1, dtype="f4")
            with np.errstate(over="ignore", invalid="ignore"):
                np.add.at(values, groups, x[order])
            if not np.isfinite(values).all():
                raise ValueError("Non-finite result after duplicate accumulation")
            flat = flat[change]
            x = values
            col = flat % g
        nonzero = x != 0
        if not nonzero.all():
            flat, col, x = flat[nonzero], col[nonzero], x[nonzero]
        if self.column_major:
            flat = col * n + flat // g
        self.locations = torch.from_numpy(flat)
        self.columns = torch.from_numpy(col.copy())
        self.values = torch.from_numpy(x.copy())

    def dense(self):
        """Return the unmasked batch as a new dense float32 CPU tensor."""
        return self._scatter(self.values)

    def _scatter(self, values):
        n, g = self.shape
        result = torch.zeros(
            (g, n) if self.column_major else (n, g), device="cpu", dtype=torch.float32
        )
        result.view(-1).scatter_(0, self.locations, values)
        return result.t() if self.column_major else result


class CompactMask(nn.Module):
    """Build a dense view from a compact CPU batch using two independent masks.

    Args:
        element (float): Probability of dropping a nonzero entry.
        feature (float): Probability of dropping a whole column in this view.
    """

    def __init__(self, element, feature):
        super().__init__()
        self.element = float(element)
        self.feature = float(feature)
        if not 0 <= self.element <= 1 or not 0 <= self.feature <= 1:
            raise ValueError("Expected probabilities between 0 and 1")

    @torch.no_grad()
    def forward(self, batch):
        """Generate one dense, masked view without tracking gradients.

        Args:
            batch (CompactBatch): Sparse CPU entries for a training batch. In
                evaluation mode a dense tensor also passes through unchanged.

        Returns:
            torch.Tensor: One tensor of shape (cells, features). Call again for
                independent masks. In evaluation mode no entries are masked.
        """
        if not self.training:
            return batch.dense() if isinstance(batch, CompactBatch) else batch
        if not isinstance(batch, CompactBatch):
            raise TypeError("Training requires compact entries")
        values = batch.values
        if values.numel() and self.element:
            keep = torch.bernoulli(torch.full(values.shape, 1 - self.element, device="cpu")).bool()
            values = torch.where(keep, values, 0.0)
        if self.feature:
            features = torch.rand(batch.shape[1], device="cpu") >= self.feature
            # Multiplication, including negative value times zero, matches the
            # reference's signed-zero bits. Dropping these coordinates would not.
            values = values * features.index_select(0, batch.columns)
        return batch._scatter(values)


def _validate_compact(adata, config):
    from scipy import sparse

    if config.preload_dense or config.chunked:
        raise ValueError("compact_masks requires preload_dense=False and chunked=False.")
    if torch.device(config.device).type != "cpu" or config.num_workers not in (0, None):
        raise ValueError("compact_masks requires device='cpu' with zero workers.")
    if (
        config.use_decoder
        or config.use_classifier
        or config.use_importance_mask
        or config.class_key is not None
        or config.covariate_embedding_dims
        or config.p_intra_knn
    ):
        raise ValueError(
            "compact_masks supports HCL with optional domains and no auxiliary heads."
        )
    if config.normalize_total or config.log1p:
        raise ValueError(
            "compact_masks requires preprocessed input without normalization or log1p."
        )
    if adata.isbacked or not (sparse.isspmatrix_csr(adata.X) or sparse.isspmatrix_csc(adata.X)):
        raise ValueError("compact_masks requires an in-memory SciPy CSR or CSC matrix.")
    if adata.X.dtype != np.float32 or not np.isfinite(adata.X.data).all():
        raise ValueError("compact_masks requires finite float32 input.")
    if config.num_workers is None:
        config.num_workers = 0


class _CompactCollator:
    """Gather sparse rows only for training. Keep the ordinary domain codes."""

    def __init__(self, dataset):
        from scipy import sparse

        if dataset.class_labels is not None or dataset.covariate_tensors:
            raise ValueError("Unexpected classification or covariate labels in compact training.")
        self.domains = dataset.domain_labels
        x = dataset.adata.X
        self.column_major = sparse.isspmatrix_csc(x)
        if not self.column_major and not sparse.isspmatrix_csr(x):
            raise ValueError("Expected SciPy CSR or CSC input for compact training.")
        # CSC requires an extra row-oriented copy. CSR can be used directly.
        self.matrix = x.tocsr(copy=False)

    def __call__(self, indices):
        idx = np.asarray(indices, dtype=np.int64)
        part = self.matrix[idx].tocoo(copy=False)
        batch = CompactBatch(
            part.row, part.col, part.data, part.shape, column_major=self.column_major
        )
        return {
            "input": batch,
            "idx": torch.from_numpy(idx),
            "domain": self.domains[idx],
            "class": None,
        }
