"""Read and write matched configuration and weight files for inference."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(directory, model, config):
    """Publish weights first. A visible config completes the pair."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    checkpoint_id = f"{stamp}_{uuid4().hex}"
    with TemporaryDirectory(dir=directory) as staging:
        weights = Path(staging) / f"final_model_{checkpoint_id}.pt"
        metadata = Path(staging) / f"config_{checkpoint_id}.json"
        torch.save(model.state_dict(), weights)
        # Bind the configuration to the exact weights, even for two models of equal size.
        payload = dict(config, weights_sha256=_sha256(weights))
        metadata.write_text(json.dumps(payload, indent=4), encoding="utf-8")
        weights.replace(directory / weights.name)
        metadata.replace(directory / metadata.name)
    return checkpoint_id


def _pairs(directory):
    # Also accept older unsuffixed pairs and minute-resolution file names.
    for metadata in directory.glob("config*.json"):
        suffix = metadata.stem[len("config") :]
        if suffix and not suffix.startswith("_"):
            continue
        weights = directory / f"final_model{suffix}.pt"
        if metadata.is_file() and weights.is_file():
            yield suffix.removeprefix("_"), metadata, weights


def load_checkpoint(directory, checkpoint_id=None):
    """Choose a complete pair by config mtime, or select a specific saved fit."""
    candidates = (
        pair for pair in _pairs(directory) if checkpoint_id is None or pair[0] == checkpoint_id
    )
    pair = max(candidates, default=None, key=lambda p: (p[1].stat().st_mtime_ns, p[0]))
    if pair is None:
        requested = "" if checkpoint_id is None else f" for {checkpoint_id!r}"
        raise FileNotFoundError(
            f"No matching config and final_model files{requested} in {directory}"
        )
    selected_id, metadata, weights = pair
    config = json.loads(metadata.read_text(encoding="utf-8"))
    expected = config.pop("weights_sha256", None)
    if expected is not None and _sha256(weights) != expected:
        raise ValueError(f"Checkpoint weights do not match {metadata.name}.")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    return selected_id, weights, config, state
