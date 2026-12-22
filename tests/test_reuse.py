"""Prediction during a full fit can read its own freshly preloaded snapshot."""

import numpy as np
import pytest
from scipy import sparse

from .synthetic import cells, small_model


@pytest.mark.parametrize("matrix", [sparse.csr_matrix, sparse.csc_matrix])
def test_one_dense_preload_and_no_stale_query(matrix, monkeypatch):
    a = cells()
    a.X = matrix(a.X)
    calls = []
    original = matrix.toarray

    def record(self, *args, **kwargs):
        calls.append(self.shape)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(matrix, "toarray", record)
    model = small_model(a)
    model.fit_transform(save_model=False)
    assert calls == [a.shape]
    assert model.data_manager.train_sampler is None
    produced = a.obsm["Concord"].copy()
    model.predict_adata(a)
    np.testing.assert_array_equal(a.obsm["Concord_pred"], produced)
    a.X = matrix(a.shape, dtype=np.float32)
    model.predict_adata(a)
    assert not np.array_equal(a.obsm["Concord_pred"], produced)
    model.init_dataloader(use_sampler=False)
    np.testing.assert_array_equal(model.predict(model.loader)[0], a.obsm["Concord_pred"])


def test_full_prediction_after_split_uses_all_cells():
    a = cells()
    model = small_model(a, train_frac=0.75)
    model.fit_transform(save_model=False)
    assert a.obsm["Concord"].shape == (64, 5)
    model.predict_adata(a)
    np.testing.assert_array_equal(a.obsm["Concord_pred"], a.obsm["Concord"])


def test_reused_loader_retains_preprocessed_values_and_order():
    a = cells()
    a.X = sparse.csc_matrix(np.ceil(5 * a.X))
    model = small_model(
        a,
        normalize_total=True,
        log1p=True,
        copy_adata=True,
        input_feature=["gene4", "gene0", "gene10"],
    )
    model.fit_transform(save_model=False)
    assert not model.data_manager.normalize_total and not model.data_manager.log1p
    model.init_dataloader(use_sampler=False)
    np.testing.assert_array_equal(model.predict(model.loader)[0], a.obsm["Concord"])
