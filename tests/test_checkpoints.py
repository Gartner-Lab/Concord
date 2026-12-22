"""Checkpoint publication, strict restore and intentional partial transfer."""

import json
import os
from unittest.mock import patch

import pytest
import torch

from concord import Concord
from .synthetic import cells, small_model


def paths(directory, checkpoint_id):
    return (
        directory / f"config_{checkpoint_id}.json",
        directory / f"final_model_{checkpoint_id}.pt",
    )


def save_fit(directory, seed=42):
    model = small_model(cells(), save_dir=directory, seed=seed, n_epochs=1)
    model.fit_transform()
    return model


def test_choose_newest_complete_pair_or_specific_fit(tmp_path):
    first = save_fit(tmp_path)
    second = save_fit(tmp_path, seed=7)
    assert first.checkpoint_id != second.checkpoint_id
    a_config, a_weights = paths(tmp_path, first.checkpoint_id)
    b_config, b_weights = paths(tmp_path, second.checkpoint_id)
    assert all(file.is_file() for file in [a_config, a_weights, b_config, b_weights])

    # Deliberately make different fits newest by configuration and weight times.
    os.utime(a_config, (100, 100))
    os.utime(b_config, (200, 200))
    os.utime(a_weights, (400, 400))
    os.utime(b_weights, (300, 300))
    (tmp_path / "config_orphan.json").write_text("{}")
    (tmp_path / "final_model_incomplete.pt").write_bytes(b"unfinished")

    with patch("torch.load", wraps=torch.load) as read:
        latest = Concord.load(tmp_path, device="cpu")
        assert read.call_count == 1 and read.call_args.kwargs["weights_only"] is True
    original = Concord.load(tmp_path, device="cpu", checkpoint_id=first.checkpoint_id)
    for saved, restored in [(first, original), (second, latest)]:
        assert restored.checkpoint_id == saved.checkpoint_id
        assert not restored.model.training
        assert restored.config.seed == saved.config.seed
        torch.testing.assert_close(
            saved.model.state_dict(), restored.model.state_dict(), rtol=0, atol=0
        )
    with pytest.raises(FileNotFoundError, match="matching"):
        Concord.load(tmp_path, checkpoint_id="orphan")


def test_unpaired_files_are_never_combined(tmp_path):
    (tmp_path / "config_a.json").write_text("{}")
    (tmp_path / "final_model_b.pt").write_bytes(b"unfinished")
    with pytest.raises(FileNotFoundError, match="matching"):
        Concord.load(tmp_path)


def test_different_weights_of_same_shape_are_detected(tmp_path):
    a, b = save_fit(tmp_path, seed=1), save_fit(tmp_path, seed=2)
    weights_a = paths(tmp_path, a.checkpoint_id)[1]
    weights_b = paths(tmp_path, b.checkpoint_id)[1]
    weights_b.write_bytes(weights_a.read_bytes())
    with pytest.raises(ValueError, match="do not match"):
        Concord.load(tmp_path, checkpoint_id=b.checkpoint_id)


def test_interrupted_write_preserves_previous_pair(tmp_path, monkeypatch):
    first = save_fit(tmp_path)
    contents = set(tmp_path.iterdir())

    def interrupt(state, path):
        path.write_bytes(b"unfinished")
        raise OSError("interrupted")

    monkeypatch.setattr(torch, "save", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        save_fit(tmp_path, seed=7)
    assert set(tmp_path.iterdir()) == contents
    assert Concord.load(tmp_path, device="cpu").checkpoint_id == first.checkpoint_id


@pytest.mark.parametrize("suffix", ["", "_Jan15-0832"])
def test_restore_legacy_files_without_digest(tmp_path, suffix):
    model = small_model(cells())
    model.init_model()
    model.save_model(model.model, tmp_path / f"final_model{suffix}.pt")
    config = model.config.to_dict()
    config.pop("legacy_verbose_sampling")
    (tmp_path / f"config{suffix}.json").write_text(json.dumps(config))
    restored = Concord.load(tmp_path, device="cpu")
    torch.testing.assert_close(
        restored.model.state_dict(), model.model.state_dict(), rtol=0, atol=0
    )


@pytest.mark.parametrize("change", ["missing", "unexpected", "shape"])
def test_inference_rejects_incompatible_state_dicts(tmp_path, change):
    model = small_model(cells())
    model.init_model()
    state = model.model.state_dict()
    if change == "missing":
        state.pop("encoder.0.bias")
    elif change == "unexpected":
        state["unused"] = torch.ones(1)
    else:
        state["encoder.0.bias"] = torch.ones(2)
    torch.save(state, tmp_path / "final_model_legacy.pt")
    (tmp_path / "config_legacy.json").write_text(json.dumps(model.config.to_dict()))
    with pytest.raises(RuntimeError, match="state_dict"):
        Concord.load(tmp_path, device="cpu")


def test_partial_transfer_is_explicit_and_keeps_new_head(tmp_path):
    original = save_fit(tmp_path)
    weights = paths(tmp_path, original.checkpoint_id)[1]
    model = small_model(cells(), use_classifier=True, class_key="label", pretrained_model=weights)
    with patch("concord.model.model.logger.warning") as warning:
        model.init_model()
    assert warning.called
    torch.testing.assert_close(
        original.model.encoder.state_dict(), model.model.encoder.state_dict(), rtol=0, atol=0
    )
    assert model.model.classifier[-1].out_features == 2
    assert model.config.to_dict()["pretrained_model"] == str(weights)
    with pytest.raises(RuntimeError, match="Missing key"):
        model.model.load_model(weights, "cpu")
    bad = tmp_path / "unrelated.pt"
    torch.save({"unrelated": torch.ones(5)}, bad)
    with pytest.raises(ValueError, match="No compatible"):
        model.model.load_model(bad, "cpu", strict=False)
