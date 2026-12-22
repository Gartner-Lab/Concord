"""Feature and category identity across splits and checkpoint reuse."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse

from concord import Concord
from concord.model.anndataset import AnnDataset
from .synthetic import cells, small_model


def test_align_all_features_after_reload(tmp_path):
    a = cells()
    small_model(a, save_dir=tmp_path).fit_transform()
    query = cells()[:, ::-1].copy()
    Concord.load(tmp_path, device="cpu").predict_adata(query, domain_key="batch")
    np.testing.assert_array_equal(query.obsm["Concord_pred"], a.obsm["Concord"])


def test_subset_keeps_training_class_codes():
    a = cells()
    ds = AnnDataset(a, domain_key="batch", class_key="label")
    rows = np.flatnonzero(a.obs["label"] == "Y")
    assert torch.equal(ds.subset(rows).class_labels, ds.class_labels[rows])


@pytest.mark.parametrize("features", [[], ["gene1", "gene1"], ["missing"], {"gene2", "gene1"}])
def test_reject_ambiguous_or_missing_training_selection(features):
    with pytest.raises(ValueError, match="unique|missing|ordered"):
        small_model(cells(), input_feature=features)


def test_invalid_query_does_not_mutate_data_or_fit():
    a = cells()
    model = small_model(a)
    model.fit_transform(save_model=False)
    config = model.config.to_dict()
    for query, message in [(cells()[:, 1:].copy(), "missing"), (cells(), "unique")]:
        if message == "unique":
            query.var_names = ["gene1"] * query.n_vars
            with pytest.raises(ValueError, match="unique"):
                small_model(query)
        with pytest.raises(ValueError, match=message):
            model.predict_adata(query)
        assert not query.obsm and "tmp_domain_label" not in query.obs
        assert config == model.config.to_dict()


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_predict_raw_query_preserves_original_matrix_and_training_state(matrix):
    a = cells()
    counts = np.ceil(a.X * 10)
    a.X = matrix(counts)
    selected = pd.Index(["gene9", "gene4", "gene7", "gene3"])
    model = small_model(
        a, input_feature=selected, copy_adata=True, normalize_total=True, log1p=True
    )
    model.fit_transform(save_model=False)
    state = model.config.to_dict()
    loader = model.loader
    query = a[::-1, ::-1].copy()
    query.obs = query.obs.drop(columns="batch")
    query.obsm.clear()
    original_obs = query.obs.copy()
    for _ in range(2):
        model.predict_adata(query)
        np.testing.assert_array_equal(query.obsm["Concord_pred"], a.obsm["Concord"][::-1])
        actual = query.X.toarray() if sparse.issparse(query.X) else query.X
        np.testing.assert_array_equal(actual, counts[::-1, ::-1])
        pd.testing.assert_frame_equal(query.obs, original_obs)
        assert model.config.to_dict() == state
        assert model.loader is loader
    # Predicting the already preprocessed training object must skip preprocessing.
    model.predict_adata(model.adata)
    np.testing.assert_array_equal(model.adata.obsm["Concord_pred"], a.obsm["Concord"])


def test_positional_selection_is_saved_as_names(tmp_path):
    a = cells()
    model = small_model(a, input_feature=[4, 0, -1], save_dir=tmp_path)
    model.fit_transform()
    restored = Concord.load(tmp_path, device="cpu")
    assert restored.config.input_feature == ["gene4", "gene0", "gene19"]
    query = cells()[:, ::-1].copy()
    restored.predict_adata(query)
    np.testing.assert_array_equal(query.obsm["Concord_pred"], a.obsm["Concord"])


def test_legacy_all_feature_checkpoint_warns_and_checks_width(tmp_path):
    a = cells()
    small_model(a, save_dir=tmp_path).fit_transform()
    (config_path,) = tmp_path.glob("config_*.json")
    config = json.loads(config_path.read_text())
    config["input_feature"] = None
    config.pop("covariate_categories")
    config_path.write_text(json.dumps(config))
    legacy = Concord.load(tmp_path, device="cpu")
    query = cells()
    with pytest.warns(UserWarning, match="positional order"):
        legacy.predict_adata(query)
    np.testing.assert_array_equal(query.obsm["Concord_pred"], a.obsm["Concord"])
    with pytest.raises(ValueError, match="width"):
        legacy.predict_adata(cells()[:, :-1].copy())


def annotated():
    a = cells()
    a.obs["factor"] = pd.Categorical(np.arange(len(a)) % 4, categories=[2, 0, 1, 3])
    return a


@pytest.mark.parametrize("preload", [True, False])
def test_nested_subsets_keep_every_label_and_covariate(preload):
    a = annotated()
    dataset = AnnDataset(
        a, domain_key="batch", class_key="label", covariate_keys=["factor"], preload_dense=preload
    )
    rows = np.arange(3, 64, 4)
    subset = dataset.subset(rows).subset([3, 2, 1, 0])
    assert torch.equal(subset.domain_labels, torch.ones(4, dtype=torch.long))
    assert torch.equal(subset.class_labels, torch.ones(4, dtype=torch.long))
    assert torch.equal(subset.covariate_tensors["factor"], torch.full((4,), 3))


def test_chunks_and_validation_use_global_codes(monkeypatch):
    # Force each chunk to contain only one domain, class and covariate.
    order = np.concatenate([np.arange(start, 64, 4) for start in range(4)])
    a = annotated()[order].copy()
    model = small_model(
        a,
        use_classifier=True,
        class_key="label",
        chunked=True,
        chunk_size=16,
        covariate_embedding_dims={"factor": 3},
    )
    model.init_dataloader(train_frac=0.5)
    monkeypatch.setattr(np.random, "shuffle", lambda x: None)
    for train, validation, rows in model.loader:
        for loader in (train, validation):
            dataset = loader.dataset
            original = a.obs.iloc[rows[0]]
            for key, codes in (
                ("batch", dataset.domain_labels),
                ("label", dataset.class_labels),
                ("factor", dataset.covariate_tensors["factor"]),
            ):
                expected = a.obs[key].cat.categories.get_loc(original[key])
                assert torch.all(codes == expected)
        assert torch.equal(train.batch_sampler.domain_ids, train.dataset.domain_labels)


@pytest.mark.parametrize("chunked", [False, True])
def test_classifier_and_decoder_queries_use_training_vocabularies(tmp_path, chunked):
    a = annotated()
    model = small_model(
        a,
        use_classifier=True,
        class_key="label",
        use_decoder=True,
        decoder_dims=[8],
        covariate_embedding_dims={"factor": 3},
        save_dir=tmp_path,
        chunked=chunked,
        chunk_size=32,
    )
    model.fit_transform(return_decoded=True)
    restored = Concord.load(tmp_path, device="cpu")
    pd.testing.assert_frame_equal(restored.get_domain_embeddings(), model.get_domain_embeddings())
    embeddings = restored.get_covariate_embeddings()
    pd.testing.assert_frame_equal(embeddings["factor"], model.get_covariate_embeddings()["factor"])
    assert embeddings["factor"].index.tolist() == [2, 0, 1, 3]

    rows = np.arange(3, 64, 4)
    query = annotated()[rows, ::-1].copy()
    query.obs["source"] = query.obs.pop("batch")
    assert query.obs["source"].cat.categories.tolist() == ["b"]
    assert query.obs["factor"].cat.categories.tolist() == [3]
    before = restored.config.to_dict()
    for _ in range(2):
        restored.predict_adata(query, domain_key="source", return_decoded=True)
        np.testing.assert_array_equal(query.obsm["Concord_pred"], a.obsm["Concord"][rows])
        np.testing.assert_array_equal(
            query.layers["Concord_pred_decoded"], a.layers["Concord_decoded"][rows, ::-1]
        )
        np.testing.assert_array_equal(query.obs["Concord_pred_class_true"], query.obs["label"])
        assert query.obs.columns.is_unique
        assert before == restored.config.to_dict()

    # Neither missing classifier annotations nor new domains should block encoding.
    unlabelled = cells()
    unlabelled.obs = pd.DataFrame({"batch": "new"}, index=unlabelled.obs_names)
    restored.predict_adata(unlabelled)
    assert "Concord_pred_class_pred" in unlabelled.obs
    assert "Concord_pred_class_true" not in unlabelled.obs
    assert "tmp_domain_label" not in unlabelled.obs
    unlabelled.obs["label"] = "unseen"
    restored.predict_adata(unlabelled, output_key="novel")
    assert (unlabelled.obs["novel_class_true"] == "unseen").all()
    assert set(unlabelled.obs["novel_class_pred"]) <= {"X", "Y"}


def test_decoder_uses_known_domain_and_rejects_unknown_covariate(tmp_path):
    a = annotated()
    model = small_model(
        a,
        use_decoder=True,
        decoder_dims=[8],
        covariate_embedding_dims={"factor": 3},
        save_dir=tmp_path,
    )
    model.fit_transform(return_decoded=True, decoder_domain="b")
    query = annotated()
    query.obs["batch"] = "new"
    with pytest.raises(ValueError, match="unknown.*batch"):
        model.predict_adata(query, return_decoded=True)
    assert not query.obsm
    del query.obs["batch"]
    with pytest.raises(ValueError, match="domain_key"):
        model.predict_adata(query, return_decoded=True)
    model.predict_adata(query, return_decoded=True, decoder_domain="b")
    np.testing.assert_array_equal(
        query.layers["Concord_pred_decoded_b"], a.layers["Concord_decoded_b"]
    )
    query.obs["factor"] = 99
    with pytest.raises(ValueError, match="unknown.*factor"):
        model.predict_adata(query, return_decoded=True, decoder_domain="a")


def test_subset_decoder_columns_have_feature_names():
    a = cells()
    genes = ["gene6", "gene1", "gene4"]
    model = small_model(a, input_feature=genes, use_decoder=True, decoder_dims=[8])
    model.fit_transform(return_decoded=True, save_model=False)
    decoded = a.obsm["Concord_decoded"]
    assert decoded.columns.tolist() == genes
    query = cells()[:, genes[::-1]].copy()
    model.predict_adata(query, return_decoded=True)
    np.testing.assert_array_equal(
        query.layers["Concord_pred_decoded"], decoded.to_numpy()[:, ::-1]
    )


def test_legacy_decoder_requires_complete_covariate_order(tmp_path):
    a = annotated()
    model = small_model(
        a,
        use_decoder=True,
        decoder_dims=[8],
        covariate_embedding_dims={"factor": 3},
        save_dir=tmp_path,
    )
    model.fit_transform(return_decoded=True)
    (config_path,) = tmp_path.glob("config_*.json")
    config = json.loads(config_path.read_text())
    config.pop("covariate_categories")
    config_path.write_text(json.dumps(config))
    restored = Concord.load(tmp_path, device="cpu")
    query = annotated()
    with pytest.warns(UserWarning, match="categorical order"):
        restored.predict_adata(query, return_decoded=True)
    np.testing.assert_array_equal(
        query.layers["Concord_pred_decoded"], a.layers["Concord_decoded"]
    )
    with pytest.raises(ValueError, match="complete training category order"):
        restored.predict_adata(annotated()[::2].copy(), return_decoded=True)


def test_model_preserves_label_tables_when_observations_are_recategorized():
    a = annotated()
    model = small_model(
        a, use_classifier=True, class_key="label", covariate_embedding_dims={"factor": 3}
    )
    expected = {key: a.obs[key].cat.codes.to_numpy().copy() for key in a.obs}
    for key in a.obs:
        a.obs[key] = a.obs[key].cat.reorder_categories(a.obs[key].cat.categories[::-1])
    model.init_dataloader(use_sampler=False)
    batch = next(iter(model.loader[0][0]))
    for key, tensor in [("label", "class"), ("batch", "domain"), ("factor", "factor")]:
        np.testing.assert_array_equal(batch[tensor].numpy(), expected[key][:8])


def test_implicit_training_features_can_be_a_subset_of_query_after_reload(tmp_path):
    a = cells()[:, [4, 7, 1, 19]].copy()
    model = small_model(a, save_dir=tmp_path)
    model.fit_transform()
    restored = Concord.load(tmp_path, device="cpu")
    assert restored.config.input_feature == a.var_names.tolist()
    query = cells()
    before = query.X.copy()
    restored.predict_adata(query)
    np.testing.assert_array_equal(query.X, before)
    np.testing.assert_array_equal(query.obsm["Concord_pred"], a.obsm["Concord"])


def test_implicit_domain_preserves_existing_observations_and_classes(tmp_path):
    a = cells()
    a.obs["tmp_domain_label"] = a.obs["label"]
    a.obs["tmp_domain_label_1"] = np.arange(len(a))
    original = a.obs.copy()
    options = dict(domain_key=None, class_key="tmp_domain_label", use_classifier=True)
    model = small_model(a, save_dir=tmp_path, **options)
    assert model.config.unique_classes.tolist() == ["X", "Y"]
    assert model.config.unique_domains == ["single_domain"]
    assert model.config.domain_key not in original
    model.fit_transform()
    pd.testing.assert_frame_equal(a.obs[original.columns], original)
    restored = Concord.load(tmp_path, device="cpu", checkpoint_id=model.checkpoint_id)
    assert restored.config.domain_key == model.config.domain_key
    assert restored.config.unique_classes.tolist() == ["X", "Y"]
    columns = a.obs.columns.copy()
    assert small_model(a, **options).config.domain_key == model.config.domain_key
    assert a.obs.columns.equals(columns)


@pytest.mark.parametrize("role", ["class", "covariate"])
def test_implicit_domain_cannot_fill_a_missing_label(role):
    key = "tmp_domain_label"
    options = (dict(class_key=key, use_classifier=True) if role == "class"
               else dict(covariate_embedding_dims={key: 2}))
    a = cells()
    with pytest.raises(ValueError, match=key):
        small_model(a, domain_key=None, **options)
    assert key not in a.obs


def test_chunk_loader_preserves_codes_for_plain_observations():
    from concord.model.chunkloader import ChunkLoader
    from concord.model.dataloader import DataLoaderManager

    a = cells()
    a.obs["batch"] = a.obs["batch"].astype(object)
    a.obs.loc[a.obs.index[1:], "batch"] = "b"
    a.obs["label"] = a.obs["label"].cat.reorder_categories(["Y", "X"])
    a.obs["group"] = np.resize([10, 5, 7], len(a))
    original = a.obs.copy()
    manager = DataLoaderManager(
        "batch", class_key="label", covariate_keys=["group"], normalize_total=False,
        log1p=False, use_sampler=False, train_frac=1.0, num_workers=0, batch_size=8,
    )
    chunks = ChunkLoader(a, manager, 8)
    for loader, _, positions in chunks:
        dataset = loader.dataset
        for tensor, key in [(dataset.domain_labels, "batch"), (dataset.class_labels, "label"),
                            (dataset.covariate_tensors["group"], "group")]:
            np.testing.assert_array_equal(tensor.numpy(), pd.Categorical(original[key]).codes[positions])
    pd.testing.assert_frame_equal(a.obs, original)
