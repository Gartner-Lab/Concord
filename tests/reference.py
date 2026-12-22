"""Record the CPU training trajectory for same-host comparisons across installs."""

import argparse
import hashlib
import json
import shutil
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from scipy import sparse

import concord
from concord.model.dataloader import DataLoaderManager
from concord.model.sampler import ConcordSampler
from .synthetic import cells, small_model


def fingerprint(tensor):
    array = tensor.detach().cpu().numpy()
    digest = hashlib.sha256()
    digest.update(str((array.shape, array.dtype)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def trace(directory, matrix=None, **options):
    a = cells()
    if matrix is not None:
        a.X = matrix(a.X)
        options.update(preload_dense=False, num_workers=0)
    model = small_model(a, save_dir=directory, input_feature=a.var_names.tolist(), **options)
    model.init_model()
    network = model.model
    result = {
        "batches": [],
        "views": [],
        "projections": [],
        "losses": [],
        "updates": [],
        "validation": [],
    }

    # Observe yielded rows only. Calling len() on a fresh sampler advances the RNG.
    iterate = ConcordSampler.__iter__

    def observe_batches(sampler):
        for batch in iterate(sampler):
            result["batches"].append(batch)
            yield batch

    def projection(layer, inputs, output):
        result["views"].append(fingerprint(inputs[0]))
        result["projections"].append(fingerprint(output))

    def update(optimizer, args, kwargs):
        state = {}
        for name, param in network.named_parameters():
            state[name] = fingerprint(param)
            if param.grad is not None:
                state[name + ".grad"] = fingerprint(param.grad)
            for key, value in optimizer.state.get(param, {}).items():
                state[name + "." + key] = fingerprint(value)
        result["updates"].append(
            {
                "lr": optimizer.param_groups[0]["lr"],
                "rng": fingerprint(torch.get_rng_state()),
                "parameters": state,
            }
        )

    init_trainer = model.init_trainer

    def instrument():
        init_trainer()
        trainer = model.trainer
        trainer.optimizer.register_step_post_hook(update)

        def record_loss(layer, inputs, output):
            group = "losses" if network.training else "validation"
            result[group].append(output.item())

        trainer.clr_criterion.register_forward_hook(record_loss)

    hook = network.encoder[0].register_forward_hook(projection)
    with patch.object(ConcordSampler, "__iter__", observe_batches), patch.object(
        model, "init_trainer", instrument
    ):
        model.train()
    hook.remove()
    steps = len(result["updates"])
    assert steps > 0 and len(result["batches"]) == len(result["losses"]) == steps
    assert len(result["views"]) == 2 * (steps + len(result["validation"]))
    assert bool(result["validation"]) == (model.config.train_frac < 1)
    result["scheduler_steps"] = model.trainer.scheduler.last_epoch
    result["final_lr"] = model.trainer.optimizer.param_groups[0]["lr"]
    result["training_rng"] = fingerprint(torch.get_rng_state())

    model.init_dataloader(use_sampler=False)
    embedding = model.predict(model.loader)[0]
    restored = concord.Concord.load(directory, device="cpu")
    restored.predict_adata(a, domain_key="batch")
    result["embedding"] = fingerprint(torch.from_numpy(embedding))
    result["reloaded"] = fingerprint(torch.from_numpy(a.obsm["Concord_pred"]))
    assert result["embedding"] == result["reloaded"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Expected parent of the imported concord directory"
    )
    parser.add_argument("output", type=Path)
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument(
        "--export-checkpoint", type=Path, help="Save the quiet fit in a new directory"
    )
    checkpoints.add_argument(
        "--check-checkpoint", type=Path, help="Check a trusted quiet fit from another install"
    )
    args = parser.parse_args()
    origin = Path(concord.__file__).resolve()
    if origin != (args.root / "concord" / "__init__.py").resolve():
        raise RuntimeError(f"Imported {origin} instead of the package under {args.root}")
    print("Testing", origin, "with PyTorch", torch.__version__)
    torch.set_num_threads(1)
    results = {}
    for name, options in [
        ("quiet", {}),
        ("verbose", {"verbose": True}),
        ("validation", {"train_frac": 0.75}),
        ("csr", {"matrix": sparse.csr_matrix}),
        ("csc", {"matrix": sparse.csc_matrix}),
    ]:
        # 1.0.13 does not forward num_workers. Pin it for sparse runs only.
        manager = (
            partial(DataLoaderManager, num_workers=0) if "matrix" in options else DataLoaderManager
        )
        with TemporaryDirectory() as directory, patch(
            "concord.concord.DataLoaderManager", manager
        ):
            results[name] = trace(directory, **options)
            if name == "quiet" and args.export_checkpoint:
                shutil.copytree(directory, args.export_checkpoint)
    if args.check_checkpoint:
        query = cells()
        legacy = concord.Concord.load(args.check_checkpoint, device="cpu")
        legacy.predict_adata(query, domain_key="batch")
        actual = fingerprint(torch.from_numpy(query.obsm["Concord_pred"]))
        assert actual == results["quiet"]["embedding"], "Published checkpoint predictions changed"
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
