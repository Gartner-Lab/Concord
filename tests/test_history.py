"""History describes completed work, including deduplication and chunk-level checks."""

import copy
import json

import numpy as np
import pytest
import torch
from scipy import sparse

from concord import Concord
from concord.model.sampler import ConcordSampler
from concord.model.trainer import Trainer
from .synthetic import cells, small_model


@pytest.mark.parametrize("mode", ["preload", "csr", "compact", "heads", "chunked"])
def test_history_matches_observed_batches(monkeypatch, mode):
    data = cells()
    data.X = sparse.csr_matrix(data.X)
    options = dict(
        num_workers=0, train_frac=47 / 64, preload_dense=mode == "preload",
        compact_masks=mode == "compact", chunked=mode == "chunked", chunk_size=38,
    )
    if mode == "heads":
        options.update(
            use_classifier=True, class_key="label", use_decoder=True, decoder_dims=[12],
            use_importance_mask=True, importance_penalty_weight=0.1, decoder_weight=0.7,
            classifier_weight=1.5, clr_weight=0.8,
        )
    model = small_model(data, **options)
    assert model.history == []
    model.init_model()

    observed = []
    run = Trainer._run_epoch
    forward = Trainer.forward_pass

    def begin(self, number, dataloader, train=True):
        observed.append((number + 1, "train" if train else "val", []))
        result = run(self, number, dataloader, train)
        assert isinstance(result, float)
        assert result == np.mean([losses[0] for _, losses in observed[-1][2]])
        return result

    def capture(self, inputs, *args):
        result = forward(self, inputs, *args)
        observed[-1][2].append((inputs.shape[0], [x.item() for x in result[:5]]))
        return result

    monkeypatch.setattr(Trainer, "_run_epoch", begin)
    monkeypatch.setattr(Trainer, "forward_pass", capture)
    model.train(patience=None, save_model=False)
    assert len(model.history) == 2
    assert json.loads(json.dumps(model.history, allow_nan=False)) == model.history
    for epoch, row in enumerate(model.history, start=1):
        assert row["epoch"] == epoch
        for phase in ("train", "val"):
            batches = [
                item for i, key, items in observed if i == epoch and key == phase for item in items
            ]
            assert row[phase + "_rows"] == sum(count for count, _ in batches)
            assert row[phase + "_batches"] == len(batches)
            means = np.mean([losses for _, losses in batches], axis=0)
            fields = ("loss", "classifier", "mse", "clr", "importance_penalty")
            for name, value in zip(fields, means):
                assert row[f"{phase}_{name}"] == pytest.approx(value, abs=1e-12, rel=1e-12)
            if mode == "heads":
                assert all(x > 0 for x in means)
        if mode != "chunked":
            assert row["val_rows"] == 17 and row["val_batches"] == 2
            assert row["val_loss"] == row["chunks"][0]["val_loss"]
        assert row["stopped_early"] is False
    best = min(
        (chunk["val_loss"], row["epoch"], chunk["chunk"])
        for row in model.history for chunk in row["chunks"]
    )
    last = model.history[-1]
    assert (last["best_val_loss"], last["best_epoch"], last["best_chunk"]) == best
    assert sum(row["train_batches"] for row in model.history) == next(
        iter(model.trainer.optimizer.state.values())
    )["step"].item()


def test_history_without_validation_does_not_preview_sampler(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Counting samples must not draw another epoch")

    monkeypatch.setattr(ConcordSampler, "__len__", forbidden)
    draws = []
    generate = ConcordSampler._generate_batches

    def draw(self):
        batches = generate(self)
        draws.append([len(batch) for batch in batches])
        return batches

    monkeypatch.setattr(ConcordSampler, "_generate_batches", draw)
    data = cells()
    data.obs.loc[data.obs_names[:-3], "batch"] = "a"
    model = small_model(data)
    model.fit_transform(save_model=False)
    assert len(draws) == 2
    for i, (row, sizes) in enumerate(zip(model.history, draws)):
        assert row["train_rows"] == sum(sizes) == 56  # Three cells cannot form a batch
        assert row["train_batches"] == len(sizes) == 7
        assert row["val_batches"] == row["val_rows"] == 0
        assert row["val_loss"] is row["val_mse"] is row["val_clr"] is None
        assert row["best_epoch"] is row["best_chunk"] is row["best_val_loss"] is None
        assert row["chunks"][0]["improved"] is None
        assert row["lr"] == pytest.approx(0.01 * 0.97 ** (2 * i))
        assert row["next_lr"] == pytest.approx(0.01 * 0.97 ** (2 * i + 2))


def test_stop_mid_epoch_keeps_completed_chunks_and_best_state(monkeypatch):
    model = small_model(
        cells(), chunked=True, chunk_size=16, train_frac=0.75,
        n_epochs=4, domain_key=None, batch_size=4,
    )
    model.init_model()
    snapshots = []
    validate = Trainer.validate_epoch

    def tied_checks(self, epoch, loader):
        snapshots.append(copy.deepcopy(self.model.state_dict()))
        validate(self, epoch, loader)
        return 1.0

    monkeypatch.setattr(Trainer, "validate_epoch", tied_checks)
    model.train(patience=1, save_model=False)
    (row,) = model.history
    assert row["epoch"] == row["best_epoch"] == row["best_chunk"] == 1
    assert row["stopped_early"] and row["checks_without_improvement"] == 1
    first, second = row["chunks"]
    assert first["improved"] is True and second["improved"] is False
    assert [first["lr"], second["lr"], row["next_lr"]] == pytest.approx(
        [0.01, 0.01 * 0.97, 0.01 * 0.97 ** 3]
    )
    assert row["train_rows"] == 24 and row["val_rows"] == 8
    assert row["train_batches"] == 6 and row["val_batches"] == 2
    assert len(snapshots) == 2
    torch.testing.assert_close(model.model.state_dict(), snapshots[0], rtol=0, atol=0)


def test_history_lifetime_and_checkpoint(tmp_path):
    model = small_model(cells(), save_dir=tmp_path)
    model.fit_transform()
    first = model.history
    assert len(first) == 2
    snapshot = copy.deepcopy(first)
    config = json.loads((tmp_path / f"config_{model.checkpoint_id}.json").read_text())
    assert "history" not in config
    loaded = Concord.load(tmp_path, device="cpu")
    assert loaded.history == []
    model.predict_adata(cells())
    assert model.history == snapshot
    model.config.n_epochs = 1
    model.fit_transform(save_model=False)
    assert model.history is not first and first == snapshot
    assert len(model.history) == 1 and model.history[0]["epoch"] == 1


@pytest.mark.parametrize("size", [0, -1, 3.5, False])
def test_invalid_chunk_size_has_no_epoch_history(size):
    model = small_model(cells(), chunked=True, chunk_size=size)
    with pytest.raises(ValueError, match="chunk_size"):
        model.fit_transform(save_model=False)
    assert model.history == []


def test_failed_epoch_is_not_recorded():
    model = small_model(cells()[:3].copy())
    with pytest.raises(ValueError, match="No training batches"):
        model.fit_transform(save_model=False)
    assert model.history == []


def test_metadata_stays_on_host_and_class_training_uses_labels(monkeypatch):
    model = small_model(cells(), use_classifier=True, class_key="label")
    model.init_model()
    model.init_dataloader(train_frac=1.0, use_sampler=False)
    model.init_trainer()
    batch = next(iter(model.loader[0][0]))
    idx, labels = batch["idx"], batch["class"]
    original = torch.Tensor.to
    seen = []

    def observe(tensor, *args, **kwargs):
        if tensor is idx:
            seen.append("idx")
        if tensor is labels:
            seen.append("class")
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", observe)
    model.trainer.train_epoch(0, iter([batch]))
    assert "idx" not in seen and "class" in seen
    seen.clear()
    results = model.predict(iter([batch]), sort_by_indices=True)
    assert seen == []
    expected = model.config.unique_classes[labels.numpy()[idx.numpy().argsort()]]
    np.testing.assert_array_equal(results[-1], expected)
