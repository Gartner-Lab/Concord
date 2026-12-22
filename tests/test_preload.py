"""A dense preload owns its data and preserves sparse summation semantics."""

import numpy as np
import pytest
import torch
from scipy import sparse

from concord.model.anndataset import _PreloadedDataset
from .synthetic import cells


@pytest.mark.parametrize(
    "matrix", [np.asarray, np.asfortranarray, sparse.csc_matrix, sparse.csr_matrix]
)
def test_preload_is_an_independent_row_major_snapshot(matrix):
    a = cells()
    expected = a.X.copy()
    a.X = matrix(expected.astype(np.float64))
    ds = _PreloadedDataset(a, domain_key="batch", preload_dense=True)
    assert ds.data.is_contiguous()
    if sparse.issparse(a.X):
        a.X.data[:] = 0
    else:
        a.X[:] = 0
    assert ds.data.dtype == torch.float32
    assert torch.equal(ds.data, torch.from_numpy(expected))


@pytest.mark.parametrize("matrix", [sparse.csc_matrix, sparse.csr_matrix])
def test_noncanonical_entries_use_original_conversion_order(matrix):
    a = cells()[:4, :4].copy()
    a.X = matrix(
        (
            np.array([1.0e10, -1.0, -1.0e10, 1.0, 0.0, -0.125], dtype=np.float32),
            [3, 3, 3, 3, 2, 0],
            [0, 4, 4, 5, 6],
        ),
        shape=(4, 4),
    )
    assert not a.X.has_canonical_format
    reference = torch.tensor(a.X.toarray(), dtype=torch.float32)
    ds = _PreloadedDataset(a, domain_key="batch", preload_dense=True)
    assert ds.data.is_contiguous()
    assert torch.equal(ds.data, reference)
