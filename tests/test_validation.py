"""Boundaries of the contrastive validation split, early stopping and logging."""

import copy

import numpy as np
import pytest
import torch

from concord.model.loss import NTXent_general
from concord.model.trainer import Trainer
from .synthetic import cells, small_model


@pytest.mark.parametrize(
    "size,expected", [(2, [2]), (9, [9]), (16, [8, 8]), (17, [8, 9]), (21, [8, 8, 5])]
)
@pytest.mark.parametrize("preload", [True, False])
def test_validation_visits_every_cell_exactly_once(size, expected, preload):
    model = small_model(cells(), preload_dense=preload, num_workers=0)
    model.init_dataloader(train_frac=(64 - size) / 64)
    valid = model.loader[0][1]
    batches = [batch["idx"] for batch in valid]
    assert len(valid) == len(batches)
    assert [len(batch) for batch in batches] == expected
    assert torch.equal(torch.cat(batches).sort().values, torch.arange(size))


@pytest.mark.parametrize("fraction", [0, -0.1, 1.1, 0.001, 63 / 64])
def test_impossible_training_or_validation_split(fraction):
    model = small_model(cells(), train_frac=fraction)
    with pytest.raises(ValueError, match="train_frac|split|at least two"):
        model.fit_transform(save_model=False)


def test_loss_rejects_no_negatives():
    single = torch.zeros(1, 3)
    with pytest.raises(ValueError, match="at least two"):
        NTXent_general(beta=1.0)(single, single)


def test_empty_epoch_does_not_advance_scheduler():
    model = small_model(cells()[:3].copy())
    with pytest.raises(ValueError, match="No training batches"):
        model.fit_transform(save_model=False)
    assert model.trainer.scheduler.last_epoch == 0
    assert len(model.trainer.optimizer.state) == 0


@pytest.mark.parametrize("patience,expected", [(0, 2), (1, 2), (2, 3), (None, 5)])
def test_patience_stops_on_nonimproving_checks_and_restores_best(monkeypatch, patience, expected):
    model = small_model(cells(), n_epochs=5, train_frac=0.75)
    model.init_model()
    snapshots = []

    def validate(trainer, epoch, loader):
        snapshots.append(copy.deepcopy(trainer.model.state_dict()))
        return 0.0

    monkeypatch.setattr(Trainer, "validate_epoch", validate)
    model.train(patience=patience, save_model=False)
    assert len(snapshots) == expected
    assert model.trainer.scheduler.last_epoch == 2 * expected
    torch.testing.assert_close(model.model.state_dict(), snapshots[0], rtol=0, atol=0)


def test_chunked_early_stopping_exits_both_loops(monkeypatch):
    model = small_model(cells(), chunked=True, chunk_size=32, n_epochs=5, train_frac=0.75)
    model.init_model()
    checks = []

    def validate(trainer, epoch, loader):
        checks.append(epoch)
        return float(len(checks))

    monkeypatch.setattr(Trainer, "validate_epoch", validate)
    model.train(patience=1, save_model=False)
    assert checks == [0, 0]
    assert model.trainer.scheduler.last_epoch == 3


def test_patience_zero_without_validation_runs_all_epochs():
    model = small_model(cells(), n_epochs=3)
    model.init_model()
    model.train(patience=0, save_model=False)
    assert model.trainer.scheduler.last_epoch == 6


def test_invalid_patience():
    model = small_model(cells())
    model.init_model()
    with pytest.raises(ValueError, match="patience"):
        model.train(patience=-1, save_model=False)


def test_validation_has_no_gradients_and_handles_unlabeled_split(monkeypatch):
    a = cells()
    a.obs["label"] = a.obs["label"].cat.add_categories("unknown")
    a.obs.loc[a.obs_names[48:], "label"] = "unknown"
    monkeypatch.setattr(np.random, "shuffle", lambda rows: None)
    model = small_model(
        a,
        use_classifier=True,
        class_key="label",
        unlabeled_class="unknown",
        train_frac=0.75,
        n_epochs=1,
    )
    original = Trainer.forward_pass
    seen = []

    def observe(trainer, *args, **kwargs):
        if trainer.model.training:
            assert torch.is_grad_enabled()
        else:
            seen.append(torch.is_grad_enabled())
        return original(trainer, *args, **kwargs)

    monkeypatch.setattr(Trainer, "forward_pass", observe)
    model.fit_transform(save_model=False)
    assert seen == [False, False]
    assert np.isfinite(a.obsm["Concord"]).all()
    assert (a.obs["Concord_class_true"].iloc[48:] == "unknown").all()


def test_classifier_requires_at_least_one_training_class():
    a = cells()
    a.obs["label"] = "unknown"
    with pytest.raises(ValueError, match="at least one labeled class"):
        small_model(a, use_classifier=True, class_key="label", unlabeled_class="unknown")
