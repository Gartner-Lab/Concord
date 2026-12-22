"""Sparse CPU batches must reproduce both dense training views and the next draw."""

import numpy as np
import pytest
from scipy import sparse
import torch

from concord import Concord
from concord.model.augment import FeatureDropAugment, MaskNonZerosAugment
from concord.model.compact import CompactBatch, CompactMask
from .synthetic import cells, small_model


@pytest.mark.parametrize(
    "element,feature", [(0.0, 0.0), (0.0, 0.5), (0.4, 0.0), (0.4, 0.3), (0.0, 1.0), (1.0, 1.0)]
)
@pytest.mark.parametrize("column_major", [False, True])
def test_coordinate_order_cancellation_and_signed_zero(element, feature, column_major):
    # Duplicate coordinates include both complete cancellation and an order-sensitive sum.
    rows = np.array([2, 0, 0, 5, 2, 0, 0, 5, 5, 3])
    cols = np.array([4, 9, 9, 8, 4, 9, 9, 1, 6, 3])
    x = np.array([-2.0, 1e10, -1.0, -0.25, 2.0, -1e10, 1.0, 3.75, -0.0, -0.5], "f4")
    raw = np.zeros((7, 19), dtype="f4", order="F" if column_major else "C")
    np.add.at(raw, (rows, cols), x)
    assert raw[0, 9] == 1.0 and raw[2, 4] == 0.0
    batch = CompactBatch(rows, cols, x, raw.shape, column_major=column_major)
    cols[:] = 0
    x[:] = 0
    assert batch.columns.tolist() == np.nonzero(raw)[1].tolist()
    assert batch.dense().numpy().tobytes() == raw.tobytes()
    dense = torch.from_numpy(raw)
    original = torch.nn.Sequential(MaskNonZerosAugment(element), FeatureDropAugment(feature))
    compact = CompactMask(element, feature)
    torch.manual_seed(29)
    reference = [(original(dense), torch.get_rng_state()) for _ in range(2)]
    torch.manual_seed(29)
    for target, expected_state in reference:
        output = compact(batch)
        assert output.stride() == target.stride()
        assert torch.equal(output.view(torch.int32), target.view(torch.int32))
        assert torch.equal(torch.get_rng_state(), expected_state)
    state = torch.get_rng_state()
    assert compact.eval()(dense) is dense
    assert torch.equal(compact(batch), dense)
    assert torch.equal(torch.get_rng_state(), state)


def test_empty_rows_still_draw_a_full_feature_mask():
    idx = np.empty(0, dtype="i8")
    batch = CompactBatch(idx, idx, np.empty(0, "f4"), (3, 67))
    torch.manual_seed(99)
    torch.rand(67)
    expected = torch.get_rng_state()
    torch.manual_seed(99)
    assert torch.count_nonzero(CompactMask(0.4, 0.3)(batch)) == 0
    assert torch.equal(torch.get_rng_state(), expected)


@pytest.mark.parametrize(
    "indices,values",
    [
        ([-1], [1.0]),
        ([3], [1.0]),
        ([1.5], [0.0]),
        ([1], [np.inf]),
        ([1], [np.nan]),
        ([1, 1], [np.finfo("f4").max] * 2),
        ([1, 2], [1.0]),
    ],
)
def test_invalid_coordinates(indices, values):
    with pytest.raises(ValueError):
        CompactBatch(indices, indices, np.array(values, dtype="f4"), (3, 3))


def example(layout):
    a = cells()
    a.X[0] = 0
    a.X[1, 3] = -0.5
    a.X[2, 4] = 1.375
    if layout == "zero":
        a.X = sparse.csr_matrix(a.shape, dtype="f4")
    elif layout == "csc":
        a.X = sparse.csc_matrix(a.X)
    else:
        first = sparse.csr_matrix(
            (np.array([1e10, -1.0, -1e10, 1.0, 0.0, 0.125], "f4"), [8, 8, 8, 8, 2, 1], [0, 6]),
            shape=(1, a.n_vars),
        )
        a.X = sparse.vstack([first, sparse.csr_matrix(a.X[1:])], format="csr")
        assert not a.X.has_canonical_format
    return a


@pytest.mark.parametrize("layout", ["csr", "csc", "zero"])
@pytest.mark.parametrize("fraction", [1.0, 0.75])
def test_compact_fit_validation_reload_and_input_identity(layout, fraction, tmp_path):
    a = example(layout)
    before = [v.tobytes() for v in (a.X.indices, a.X.indptr, a.X.data)]

    def fit(compact):
        x = a.copy()
        model = small_model(
            x,
            preload_dense=False,
            compact_masks=compact,
            train_frac=fraction,
            num_workers=0,
            save_dir=tmp_path if compact else None,
        )
        model.fit_transform(save_model=compact)
        assert before == [v.tobytes() for v in (x.X.indices, x.X.indptr, x.X.data)]
        return model, x.obsm["Concord"].tobytes(), torch.get_rng_state()

    ref, y, rng = fit(False)
    candidate, z, after = fit(True)
    assert y == z and torch.equal(rng, after)
    torch.testing.assert_close(
        ref.model.state_dict(), candidate.model.state_dict(), atol=0, rtol=0
    )
    torch.testing.assert_close(
        ref.trainer.optimizer.state_dict(),
        candidate.trainer.optimizer.state_dict(),
        atol=0,
        rtol=0,
    )
    restored = Concord.load(tmp_path, device="cpu", checkpoint_id=candidate.checkpoint_id)
    restored.predict_adata(a, domain_key="batch")
    assert a.obsm["Concord_pred"].tobytes() == z


def test_only_training_receives_compact_input():
    a = example("csr")
    model = small_model(a, preload_dense=False, compact_masks=True)
    assert model.config.num_workers == 0
    model.init_dataloader(train_frac=0.75)
    train, val, _ = model.loader[0]
    idx = [4, 2, 4, 0]
    gathered = train.collate_fn(idx)
    assert isinstance(gathered["input"], CompactBatch)
    assert (
        gathered["input"].dense().numpy().tobytes()
        == train.dataset.adata.X[idx].toarray().tobytes()
    )
    assert torch.equal(gathered["domain"], train.dataset.domain_labels[idx])
    assert isinstance(next(iter(val))["input"], torch.Tensor)
    model.init_dataloader(use_sampler=False)
    assert isinstance(next(iter(model.loader[0][0]))["input"], torch.Tensor)


@pytest.mark.parametrize(
    "option",
    [
        {"preload_dense": True},
        {"chunked": True},
        {"num_workers": 1},
        {"device": "mps"},
        {"log1p": True},
        {"normalize_total": True},
        {"use_decoder": True},
        {"use_classifier": True},
        {"use_importance_mask": True},
        {"covariate_embedding_dims": {"batch": 4}},
        {"p_intra_knn": 0.2},
        {"compact_masks": "auto"},
    ],
)
def test_unsupported_options_are_explicit(option):
    with pytest.raises(ValueError, match="compact_masks"):
        small_model(
            example("csr"), **dict({"compact_masks": True, "preload_dense": False}, **option)
        )


def test_compact_requires_finite_in_memory_float32(tmp_path):
    a = cells()
    for x in (a.X, sparse.csr_matrix(a.X.astype("f8")), sparse.csc_matrix(a.X * np.nan)):
        a.X = x
        with pytest.raises(ValueError, match="compact_masks"):
            small_model(a, compact_masks=True, preload_dense=False)
    import anndata as ad

    path = tmp_path / "cells.h5ad"
    example("csc").write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    try:
        with pytest.raises(ValueError, match="in-memory"):
            small_model(backed, compact_masks=True, preload_dense=False)
    finally:
        backed.file.close()
