"""The preloaded fast path must preserve public sample and batch semantics."""

import pickle

import numpy as np
import pytest
import torch
from scipy import sparse
from torch.utils.data import DataLoader, default_collate

from concord.model.anndataset import AnnDataset
from concord.model.dataloader import DataLoaderManager
from .synthetic import cells


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("heads", [True, False])
def test_batched_gather_matches_stacking_with_repeats(matrix, heads):
    a = cells()
    a.X[2] = 0
    a.X[4, 5] = -0.125
    a.X = matrix(a.X)
    a.obs["factor"] = a.obs["batch"].cat.reorder_categories(["b", "a"])
    manager = DataLoaderManager(
        "batch",
        class_key="label" if heads else None,
        covariate_keys=["factor"] if heads else None,
        preload_dense=True,
        normalize_total=False,
        log1p=False,
        use_sampler=False,
        num_workers=0,
    )
    loader, _, _ = manager.anndata_to_dataloader(a)
    rows = [4, 2, 5, 4, 63, 3]
    dataset = loader.dataset
    expected = default_collate([dataset[i] for i in rows])
    batch = loader.collate_fn(dataset.__getitems__(rows))
    assert batch.keys() == expected.keys()
    assert batch["input"].is_contiguous()
    torch.testing.assert_close(batch, expected, atol=0, rtol=0)
    # The collator also accepts the older, individual-sample fetch protocol.
    collate = pickle.loads(pickle.dumps(loader.collate_fn))
    torch.testing.assert_close(collate([dataset[i] for i in rows]), expected, atol=0, rtol=0)
    batch["input"].zero_()
    assert dataset[4]["input"][5] == -0.125


def test_public_dataset_keeps_standard_torch_collation():
    a = cells()
    dataset = AnnDataset(a, domain_key="batch", preload_dense=True)
    actual = next(iter(DataLoader(dataset, batch_size=8)))
    torch.testing.assert_close(actual["input"], torch.from_numpy(a.X[:8]), rtol=0, atol=0)
