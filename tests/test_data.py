import numpy as np
import pytest
import torch
from scipy import sparse

from concord.model.dataloader import DataLoaderManager
from .synthetic import cells, small_model


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("preload", [False, True])
def test_loader_preserves_rows_features_and_labels(matrix, preload):
    a = cells()
    a.obs["factor"] = a.obs["batch"].cat.reorder_categories(["b", "a"])
    a.X[0] = 0
    a.X[1, 3] = -0.125
    expected = a.X[:, [3, 0, 9]].copy()
    a.X = matrix(a.X)
    manager = DataLoaderManager(
        domain_key="batch",
        class_key="label",
        covariate_keys=["factor"],
        feature_list=["gene3", "gene0", "gene9"],
        normalize_total=False,
        log1p=False,
        batch_size=13,
        use_sampler=False,
        preload_dense=preload,
        device="cpu",
        num_workers=0,
    )
    loader, validation, _ = manager.anndata_to_dataloader(a)
    assert validation is None
    batches = list(loader)
    assert [len(batch["idx"]) for batch in batches] == [13, 13, 13, 13, 12]
    for key, target in [
        ("input", torch.from_numpy(expected)),
        ("idx", torch.arange(64)),
        ("domain", torch.arange(64) % 2),
        ("class", torch.arange(64) // 2 % 2),
        ("factor", 1 - torch.arange(64) % 2),
    ]:
        actual = torch.cat([batch[key] for batch in batches])
        torch.testing.assert_close(actual, target, rtol=0, atol=0)


def test_sparse_duplicates_explicit_zeros_and_cancellation():
    # The compressed matrix intentionally contains unsorted and repeated indices.
    a = cells()[:4, :4].copy()
    a.X = sparse.csr_matrix(
        (
            np.array([1.0, -2.0, -1.0, 0.0, 0.25, 0.5], dtype=np.float32),
            [2, 0, 2, 3, 1, 1],
            [0, 3, 3, 4, 6],
        ),
        shape=(4, 4),
    )
    manager = DataLoaderManager(
        "batch", use_sampler=False, normalize_total=False, log1p=False, num_workers=0, device="cpu"
    )
    loader, _, _ = manager.anndata_to_dataloader(a)
    expected = torch.zeros(4, 4)
    expected[0, 0], expected[3, 1] = -2.0, 0.75
    assert torch.equal(next(iter(loader))["input"], expected)


def test_preprocess_once_before_subsetting_and_keep_input():
    a = cells()
    a.X = np.ceil(a.X * 5)
    original = a.X.copy()
    expected = np.log1p(original / original.sum(axis=1, keepdims=True) * 1e4)
    model = small_model(
        a, copy_adata=True, input_feature=["gene4", "gene0"], normalize_total=True, log1p=True
    )
    model.fit_transform(output_key="embedding", save_model=False)
    np.testing.assert_array_equal(a.X, original)
    np.testing.assert_allclose(model.adata.X, expected, rtol=1e-6)
    np.testing.assert_allclose(model.data_manager.adata.X, expected[:, [4, 0]], rtol=1e-6)
    assert a.obsm["embedding"].shape == (64, 5)
