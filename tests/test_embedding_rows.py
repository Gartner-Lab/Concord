"""AnnDataset row access must not densify an entire sparse matrix."""

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from concord.model.anndataset import AnnDataset


def _assert_rows(dataset, name, values):
    mask = np.arange(len(values)) % 3 == 0
    for idx in (0, -1, [6, 3, -1, 3], slice(None, None, -2), mask, [], slice(1, 1)):
        actual = dataset.get_embedding(name, idx)
        assert isinstance(actual, np.ndarray)
        np.testing.assert_array_equal(actual, values[idx])
    for bad in (-len(values) - 1, len(values), [1.5], [True], [[1], [2]]):
        with pytest.raises(IndexError):
            dataset.get_embedding(name, bad)


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_select_before_densifying(layout, monkeypatch):
    values = np.arange(48, dtype="f4").reshape(8, 6)
    data = ad.AnnData(layout(values))
    data.obsm["coordinates"] = layout(values[:, :3])
    dataset = AnnDataset(data, domain_key=None)
    if sparse.issparse(data.X):
        original = layout.toarray

        def convert(matrix, *args, **kwargs):
            assert matrix.shape[0] <= 4
            return original(matrix, *args, **kwargs)

        monkeypatch.setattr(layout, "toarray", convert)
    _assert_rows(dataset, "X", values)
    _assert_rows(dataset, "coordinates", values[:, :3])


def test_old_sparse_format_without_row_indexing():
    values = np.arange(48, dtype="f4").reshape(8, 6)
    dataset = AnnDataset(ad.AnnData(values), domain_key=None)
    # Avoid constructing an AnnData with a type removed in newer releases.
    dataset.adata = SimpleNamespace(X=sparse.coo_matrix(values), isbacked=False)
    _assert_rows(dataset, "X", values)


def test_named_dataframe_and_missing_keys():
    data = ad.AnnData(shape=(8, 3))
    values = np.arange(16).reshape(8, 2)
    data.obsm["coordinates"] = pd.DataFrame(values, index=data.obs_names)
    dataset = AnnDataset(data, domain_key=None)
    _assert_rows(dataset, "coordinates", values)
    with pytest.raises(ValueError, match="absent"):
        dataset.get_embedding("absent", 1)
    with pytest.raises(ValueError, match="missing"):
        dataset.get_embedding("X", 1)


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_backed_rows(tmp_path, layout, monkeypatch):
    values = np.arange(48, dtype="f4").reshape(8, 6)
    path = tmp_path / "input.h5ad"
    ad.AnnData(layout(values)).write_h5ad(path)
    data = ad.read_h5ad(path, backed="r")
    try:
        dataset = AnnDataset(data, domain_key=None)
        if layout is not np.asarray:
            def block_full_read(*args, **kwargs):
                pytest.fail("Unexpected materialization of the complete sparse matrix")

            monkeypatch.setattr(type(data.X), "to_memory", block_full_read)
        if layout is sparse.csc_matrix:
            with pytest.raises(ValueError, match="backed CSR"):
                dataset.get_embedding("X", 1)
        else:
            _assert_rows(dataset, "X", values)
        view = AnnDataset(data[:6], domain_key=None)
        with pytest.raises(ValueError, match="original backed"):
            view.get_embedding("X", [0, 1])
    finally:
        data.file.close()
