"""Exercise ranking, fallback and the published positional argument order."""
import inspect
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import sparse

from concord import ul


def counts(small=128, layout=np.asarray):
    rng = np.random.default_rng(151)
    rates = rng.uniform(0.05, 14, 512)
    a = rng.poisson(rates, (256, 512))
    b = rng.poisson(rates, (small, 512))
    if small < 8:
        b[:, 60:] = 0
        b[:, :60] = rng.binomial(1, 0.4, (small, 60))
    data = ad.AnnData(layout(np.vstack([a, b]).astype("f4")))
    data.obs["run"] = pd.Categorical(["A"] * 256 + ["B"] * small)
    data.var_names = [f"gene{i}" for i in range(data.n_vars)]
    return data


def test_published_positional_parameters():
    parameters = inspect.signature(ul.select_features).parameters
    positional = [k for k, v in parameters.items() if v.kind == v.POSITIONAL_OR_KEYWORD]
    assert positional == [
        "adata", "n_top_features", "flavor", "filter_gene_by_counts", "normalize",
        "log1p", "grouping", "emb_key", "k", "knn_samples", "gini_cut_qt",
        "save_path", "figsize", "subsample_frac", "random_state",
    ]
    data = counts()
    expected = ul.select_features(data, 40, flavor="seurat", normalize=True, log1p=True)
    assert ul.select_features(data, 40, "seurat", False, True, True) == expected


@pytest.mark.parametrize("flavor", ["seurat_v3", "seurat_v3_paper"])
def test_success_keeps_scanpy_batch_ranking(flavor):
    a = counts()
    control = a.copy()
    sc.pp.filter_genes(control, min_cells=10)
    sc.pp.highly_variable_genes(control, n_top_genes=80, flavor=flavor, batch_key="run")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*pooled cells.*")
        selected = ul.select_features(a, 80, flavor=flavor, batch_key="run")
    assert selected == control.var_names[control.var.highly_variable].tolist()
    assert selected != ul.select_features(a, 80, flavor=flavor)
    assert "highly_variable" not in a.var


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("size", [1, 3])
def test_small_batch_can_pool_without_mutating_input(size, layout):
    a = counts(size, layout)
    before = a.copy()
    expected = ul.select_features(a, 80)
    with pytest.warns(UserWarning, match="Retrying once with pooled cells") as captured:
        assert ul.select_features(a, 80, batch_key="run") == expected
    assert sum("Retrying once" in str(w.message) for w in captured) == 1
    with pytest.raises(RuntimeError, match="batch_key='run'"):
        ul.select_features(a, 80, batch_key="run", batch_fallback="raise")
    pd.testing.assert_frame_equal(a.obs, before.obs)
    pd.testing.assert_frame_equal(a.var, before.var)
    assert (a.X != before.X).sum() == 0 and "hvg" not in a.uns


@pytest.mark.parametrize("flavor", ["seurat_v3", "seurat_v3_paper"])
@pytest.mark.parametrize("error", [
    ValueError(b"svddc failed in l2fit."), ValueError("reciprocal condition number 1e-17"),
    np.linalg.LinAlgError("Singular matrix"),
])
def test_retry_reuses_selection_and_filters(monkeypatch, flavor, error):
    a = counts()
    a.obs["run"] = pd.Categorical(["A"] * 250 + ["B"] * 130 + ["C"] * 4)
    calls = []

    def rank(adata, *, n_top_genes, flavor, batch_key):
        calls.append((batch_key, flavor, n_top_genes, adata.obs_names.tolist(), adata.X.copy()))
        if batch_key is not None:
            raise error
        adata.var["highly_variable"] = np.arange(adata.n_vars) < n_top_genes

    monkeypatch.setattr(sc.pp, "highly_variable_genes", rank)
    with pytest.warns(UserWarning, match="pooled"):
        genes = ul.select_features(
            a, 25, flavor=flavor, batch_key="run", random_state=9, min_batch_size=6,
            subsample_frac=0.5, min_cells=20,
        )
    assert genes == a.var_names[:25].tolist()
    assert [c[0] for c in calls] == ["run", None]
    assert calls[0][1:4] == calls[1][1:4]
    assert calls[0][1:3] == (flavor, 25)
    np.testing.assert_array_equal(calls[0][4], calls[1][4])
    assert a.obs.loc[calls[0][3], "run"].value_counts().to_dict() == {"A": 125, "B": 65, "C": 0}
    assert a.n_obs == 384


def test_never_rescue_an_unrelated_error_or_different_flavor(monkeypatch):
    a = counts()
    calls = []

    def rank(adata, **options):
        calls.append(options["batch_key"])
        if options["flavor"] == "seurat":
            raise ValueError("reciprocal condition number")
        raise ValueError("invalid matrix shape")

    monkeypatch.setattr(sc.pp, "highly_variable_genes", rank)
    with pytest.raises(ValueError, match="invalid matrix shape"):
        ul.select_features(a, batch_key="run")
    with pytest.raises(ValueError, match="reciprocal condition number"):
        ul.select_features(a, batch_key="run", flavor="seurat")
    assert calls == ["run", "run"]


def test_failed_pooled_refit_is_actionable(monkeypatch):
    calls = []

    def fail(adata, **options):
        calls.append(options["batch_key"])
        raise ValueError("reciprocal condition number")

    monkeypatch.setattr(sc.pp, "highly_variable_genes", fail)
    with pytest.warns(UserWarning, match="pooled"), pytest.raises(RuntimeError, match="also failed") as err:
        ul.select_features(counts(), batch_key="run")
    assert calls == ["run", None] and isinstance(err.value.__cause__, ValueError)
    calls.clear()
    with pytest.raises(RuntimeError, match="failed on pooled cells"):
        ul.select_features(counts())
    assert calls == [None]


@pytest.mark.parametrize("options,match", [
    (dict(batch_key="unknown"), "not found"),
    (dict(batch_fallback="whatever"), "batch_fallback"),
    (dict(min_batch_size=500, batch_key="run"), "No batches"),
    (dict(min_batch_size=5), "requires batch_key"),
    (dict(min_cells=500), "No genes"),
    (dict(subsample_frac=0), "subsample_frac"),
    (dict(subsample_frac=0.001), "zero cells"),
])
def test_empty_or_invalid_input(options, match):
    with pytest.raises(ValueError, match=match):
        ul.select_features(counts(), **options)


def test_missing_labels_and_invalid_counts_are_not_pooled():
    a = counts()
    a.obs.loc["0", "run"] = np.nan
    with pytest.raises(ValueError, match="Missing batch"):
        ul.select_features(a, batch_key="run")
    for bad in (-1, np.nan, np.inf):
        a.X[0, 0] = bad
        with pytest.raises(ValueError, match="finite nonnegative"):
            ul.select_features(a)


def test_constant_input_is_stopped_before_native_fit(monkeypatch):
    a = counts()
    a.X[:] = 1
    monkeypatch.setattr(sc.pp, "highly_variable_genes", lambda *args, **kw: pytest.fail("native fit"))
    with pytest.warns(UserWarning, match="varying genes"), pytest.raises(RuntimeError, match="also failed"):
        ul.select_features(a, batch_key="run")


def test_subsample_seed_and_backed_input(tmp_path):
    a = counts(layout=sparse.csr_matrix)
    path = tmp_path / "counts.h5ad"
    a.write_h5ad(path)
    before = path.read_bytes()
    backed = ad.read_h5ad(path, backed="r")
    try:
        for key in (None, "run"):
            options = dict(batch_key=key, subsample_frac=0.5, random_state=12)
            state = np.random.get_state()
            expected = ul.select_features(a, 80, **options)
            assert ul.select_features(backed, 80, **options) == expected
            after = np.random.get_state()
            np.testing.assert_array_equal(after[1], state[1])
            assert after[2:] == state[2:]
    finally:
        backed.file.close()
    assert path.read_bytes() == before


def test_iff_on_dense_and_csr_ignores_batch_key():
    options = dict(flavor="iff", grouping="run", n_top_features=20)
    expected = ul.select_features(counts(layout=sparse.csr_matrix), **options)
    with pytest.warns(UserWarning, match="IFF ignores"):
        assert ul.select_features(counts(), batch_key="run", **options) == expected
