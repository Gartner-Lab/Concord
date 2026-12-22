import copy

import anndata as ad
import numpy as np
import pytest
import torch
from scipy import sparse

from concord import Concord
from concord.model.trainer import Trainer
from .synthetic import cells, small_model


def test_public_training_defaults():
    model = Concord(cells(), save_dir=None, device="cpu")
    expected = dict(
        batch_size=256,
        n_epochs=15,
        encoder_dims=[1000],
        latent_dim=100,
        norm_type="layer_norm",
        dropout_prob=0.0,
        element_mask_prob=0.4,
        feature_mask_prob=0.3,
        clr_temperature=0.4,
        clr_beta=1.0,
        sampler_domain_minibatch_strategy="proportional",
        p_intra_domain=1.0,
        p_intra_knn=0.0,
        knn_warmup_epochs=2,
        lr=0.01,
        schedule_ratio=0.97,
        domain_embedding_dim=8,
        train_frac=1.0,
        normalize_total=False,
        log1p=False,
        use_decoder=False,
        use_classifier=False,
        use_importance_mask=False,
        preload_dense=False,
        seed=0,
    )
    defaults = model.get_default_params()
    assert {name: defaults[name] for name in expected} == expected


@pytest.mark.parametrize("verbose", [False, True])
def test_seeded_fit_repeats_with_fixed_logging(verbose):
    def fit():
        a = cells()
        model = small_model(a, verbose=verbose)
        model.fit_transform(save_model=False)
        assert a.obsm["Concord"].shape == (64, 5)
        assert np.isfinite(a.obsm["Concord"]).all()
        assert np.any(a.obsm["Concord"].std(axis=0) > 0)
        return a.obsm["Concord"], model.model.state_dict(), torch.get_rng_state()

    torch.testing.assert_close(fit(), fit(), rtol=0, atol=0)


@pytest.mark.parametrize("chunked", [False, True])
def test_learning_rate_per_training_pass_and_epoch(chunked, monkeypatch):
    model = small_model(cells(), chunked=chunked, chunk_size=32)
    rates = []
    train_epoch = Trainer.train_epoch

    def record(trainer, epoch, loader):
        rates.append(trainer.optimizer.param_groups[0]["lr"])
        return train_epoch(trainer, epoch, loader)

    monkeypatch.setattr(Trainer, "train_epoch", record)
    model.fit_transform(save_model=False)
    # One scheduler step per trained chunk and one per outer epoch.
    powers = [0, 1, 3, 4] if chunked else [0, 2]
    assert rates == pytest.approx([0.01 * 0.97**i for i in powers])
    assert model.trainer.scheduler.last_epoch == len(powers) + 2


def test_validation_is_unmasked_and_restores_best_epoch(monkeypatch):
    model = small_model(cells(), train_frac=0.75)
    model.init_model()
    snapshots = []
    validate = Trainer.validate_epoch

    def check(trainer, epoch, loader):
        assert len(loader.dataset) == 16
        before = copy.deepcopy(trainer.model.state_dict())
        snapshots.append(before)
        steps = trainer.scheduler.last_epoch
        seen = []

        def capture(layer, args, result):
            seen.append(args[0])

        hook = trainer.model.encoder[0].register_forward_hook(capture)
        loss = validate(trainer, epoch, loader)
        hook.remove()
        assert np.isfinite(loss)
        assert not trainer.model.training and not trainer.augment.training
        assert len(seen) == 4
        assert torch.equal(seen[0], seen[1]) and torch.equal(seen[2], seen[3])
        torch.testing.assert_close(trainer.model.state_dict(), before, atol=0, rtol=0)
        assert trainer.scheduler.last_epoch == steps
        # Force the first epoch to win, independent of floating-point backend.
        return float(epoch)

    monkeypatch.setattr(Trainer, "validate_epoch", check)
    model.train(save_model=False)
    assert len(snapshots) == 2
    assert not torch.equal(snapshots[0]["encoder.0.weight"], snapshots[1]["encoder.0.weight"])
    torch.testing.assert_close(model.model.state_dict(), snapshots[0], atol=0, rtol=0)


@pytest.mark.parametrize("beta", [0.0, 1.0])
def test_knn_after_warmup(beta, monkeypatch):
    a = cells()
    model = small_model(
        a, clr_beta=beta, p_intra_knn=0.25, knn_warmup_epochs=1, sampler_knn=16, use_faiss=False
    )
    phases = []
    train_epoch = Trainer.train_epoch

    def observe(trainer, epoch, loader):
        sampler = loader.batch_sampler
        phases.append(
            (sampler.p_intra_knn, sampler.neighborhood is not None, trainer.clr_criterion.beta)
        )
        return train_epoch(trainer, epoch, loader)

    monkeypatch.setattr(Trainer, "train_epoch", observe)
    model.fit_transform(save_model=False)
    assert phases == [(0.0, False, beta), (0.25, True, beta)]
    assert a.obsm["X_concord_warmup"].shape == (64, 5)
    assert np.isfinite(a.obsm["Concord"]).all()


def test_backed_chunked_output_in_original_order(tmp_path):
    a = cells()
    a.X = sparse.csr_matrix(a.X)
    path = tmp_path / "input.h5ad"
    a.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    try:
        model = small_model(backed, chunked=True, chunk_size=32)
        model.fit_transform(save_model=False)
        with torch.no_grad():
            expected = model.model.encode(torch.from_numpy(a.X.toarray()))
        np.testing.assert_allclose(backed.obsm["Concord"], expected.numpy(), atol=1e-6, rtol=1e-5)
    finally:
        backed.file.close()


def test_optional_heads_and_unlabeled_examples():
    a = cells()
    a.obs["label"] = a.obs["label"].cat.add_categories("unknown")
    a.obs.loc[a.obs_names[::5], "label"] = "unknown"
    model = small_model(
        a,
        use_classifier=True,
        class_key="label",
        unlabeled_class="unknown",
        use_decoder=True,
        decoder_dims=[12],
        use_importance_mask=True,
        importance_penalty_weight=0.1,
        covariate_embedding_dims={"batch": 2},
    )
    model.fit_transform(output_key="result", return_decoded=True, save_model=False)
    np.testing.assert_array_equal(a.obs["result_class_true"], a.obs["label"])
    assert set(a.obs["result_class_pred"]) <= {"X", "Y"}
    probs = a.obs[["result_class_prob_X", "result_class_prob_Y"]]
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert a.layers["result_decoded"].shape == a.shape
    assert np.isfinite(a.layers["result_decoded"]).all()
    assert (model.model.importance_mask != 1).any()


@pytest.mark.parametrize("explicit", [False, True])
def test_save_reload_and_predict(tmp_path, explicit):
    a = cells()
    features = ["gene7", "gene1", "gene3", "gene0", "gene8"] if explicit else None
    model = small_model(a, input_feature=features, save_dir=tmp_path)
    model.fit_transform(output_key="fit")
    restored = Concord.load(tmp_path, device="cpu")
    torch.testing.assert_close(
        model.model.state_dict(), restored.model.state_dict(), atol=0, rtol=0
    )
    query = cells()[::-1].copy()
    if explicit:
        query = query[:, ::-1].copy()
    restored.predict_adata(query, domain_key="batch", output_key="projection")
    np.testing.assert_array_equal(query.obsm["projection"], a.obsm["fit"][::-1])
    if explicit:
        with pytest.raises(ValueError, match="missing"):
            restored.predict_adata(cells()[:, 1:].copy(), domain_key="batch")


@pytest.mark.parametrize("preload,workers", [(False, 0), (True, 2)])
def test_explicit_workers_reach_loader(preload, workers):
    model = small_model(cells(), preload_dense=preload, num_workers=workers)
    model.init_dataloader()
    assert model.loader[0][0].num_workers == workers


def test_validation_with_one_row_in_last_batch():
    model = small_model(cells(), train_frac=55 / 64, n_epochs=1)
    model.fit_transform(save_model=False)
    assert np.isfinite(model.adata.obsm["Concord"]).all()


@pytest.mark.parametrize("chunked", [False, True])
def test_verbose_can_follow_the_quiet_sequence(chunked):
    def run(verbose):
        a = cells()
        model = small_model(
            a, verbose=verbose, legacy_verbose_sampling=False, chunked=chunked, chunk_size=32
        )
        model.fit_transform(save_model=False)
        return model.model.state_dict(), a.obsm["Concord"], torch.get_rng_state()

    torch.testing.assert_close(run(True), run(False), atol=0, rtol=0)


def test_backed_file_does_not_cross_worker_boundaries(tmp_path):
    path = tmp_path / "input.h5ad"
    cells().write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    try:
        model = small_model(backed, preload_dense=False)
        model.init_dataloader()
        assert model.loader[0][0].num_workers == 0
        requested = small_model(backed, preload_dense=False, num_workers=1)
        with pytest.raises(ValueError, match="num_workers=0"):
            requested.init_dataloader()
    finally:
        backed.file.close()


def test_training_log_handlers_close_after_success_and_failure(tmp_path):
    import concord

    handlers = list(concord.logger.handlers)
    first = small_model(cells(), save_dir=tmp_path / "a", verbose=True, n_epochs=1)
    second = small_model(cells(), save_dir=tmp_path / "b", verbose=False, n_epochs=1)
    assert concord.logger.handlers == handlers
    first.fit_transform()
    original = (tmp_path / "a/run.log").read_text()
    assert first.checkpoint_id in original and first.trainer.verbose
    assert concord.logger.handlers == handlers
    second.fit_transform()
    assert not second.trainer.verbose
    assert (tmp_path / "a/run.log").read_text() == original
    with pytest.raises(ValueError, match="patience"):
        second.train(patience=-1)
    assert concord.logger.handlers == handlers
