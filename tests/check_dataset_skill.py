"""Standalone CPU checks. Run with the 1.1.0 wheel installed and the repo as cwd."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
from scipy import sparse


def check(folder, scripts):
    def run(script, *args, fail=None):
        result = subprocess.run([sys.executable, str(scripts / f"{script}.py"), *args],
                                cwd=folder, capture_output=True, text=True)
        output = result.stdout + result.stderr
        if fail:
            assert result.returncode and fail in output, output[-1500:]
        else:
            assert not result.returncode, output[-1500:]
        print("PASS", script, *args, flush=True)

    def load(name):
        return json.loads((folder / name).read_text())

    rng = np.random.default_rng(99)
    counts = rng.poisson(rng.uniform(0.02, 5, 600), size=(512, 600)).astype("float32")
    a = ad.AnnData(sparse.csr_matrix(counts))
    a.obs_names = [f"barcode-{i}" for i in range(a.n_obs)]
    a.var_names = [f"gene {i}" for i in range(a.n_vars)]
    a.obs["label"] = np.where(np.arange(a.n_obs) % 2, "a", "b")
    a.obs["run"] = np.repeat(["run 1", "run 2"], 256)
    a.obs["library"] = a.obs["run"] + a.obs["label"]
    a.obs["singleton"] = ["one"] + ["rest"] * 511
    a.var["eligible"] = np.arange(600) > 4
    a.var["bad_flag"] = "False"
    a.raw = a
    a.layers["counts"] = a.X.tocsc()
    a.X = a.X.log1p()
    a.write_h5ad(folder / "cells.h5ad")
    a[:, ::-1].copy().write_h5ad(folder / "reversed.h5ad")

    run("inspect_input", "cells.h5ad", "--json", "inspect.json")
    report = load("inspect.json")
    assert set(report["counts_candidates"]) == {"layers['counts']", "raw.X"}
    confounds = report["states_per_batch"]["library"]
    assert any(row["label"] == "label" and row["batches_with_one_state"] == 4 for row in confounds)
    run("run_concord", "--input", "cells.h5ad", "--output", "bad", fail="whole counts")
    base = ["--input", "cells.h5ad", "--counts", "counts", "--batch-key", "run", "--color-by", "label"]
    run("run_concord", *base, "--gene-mask-column", "bad_flag", "--output", "bad-mask", fail="boolean")
    opts = ["--feature-batch-key", "singleton", "--gene-mask-column", "eligible",
            "--exclude-genes-regex", "^gene 5$", "--n-features", "128"]
    run("run_concord", *base, *opts, "--batch-fallback", "raise", "--output", "strict", fail="LOESS failed")
    run("run_concord", *base, *opts, "--output", "prep", "--prepare-only")
    assert load("prep/prepare.json")["selection"]["pooled_retry"]
    prepared = ad.read_h5ad(folder / "prep/input.h5ad")
    assert not set(prepared.var_names).intersection(a.var_names[:6])
    pos = a.var_names.get_indexer(prepared.var_names)
    total = counts.sum(axis=1)
    np.testing.assert_allclose(prepared.X.toarray(),
                               np.log1p(counts[:, pos] * (np.median(total) / total[:, None])),
                               atol=1e-6, rtol=1e-6)
    options = ["--device", "cpu", "--no-umap", "--concord-option", "encoder_dims=[32]"]
    run("run_concord", *base, *opts, "--output", "full", *options)
    info = load("full/run.json")
    assert info["epochs"] == 15 and info["optimizer_steps"] == 30
    assert info["domain"] == "run" and info["prepare"]["selection"]["pooled_retry"]
    run("run_concord", "--prepared", "prep/input.h5ad", "--batch-key", "run", "--color-by", "label",
        "--output", "staged", *options)
    run("run_concord", "--prepared", "prep/input.h5ad", "--batch-key", "run", "--color-by", "label",
        "--concord-option", "compact_masks=true", "--epochs", "2", "--output", "compact", *options)
    assert load("compact/run.json")["config"]["preload_dense"] is False
    run("run_concord", *base, "--output", "full", fail="already exists")
    run("run_concord", *base, "--output", "badopt", "--concord-option", "log1p=true", fail="Unsupported")
    project = ["--input", "reversed.h5ad", "--run", "full", "--counts", "raw", "--output", "replay"]
    run("project_cells", *project)
    for location in ["staged", "replay"]:
        with np.load(folder / "full/latent.npz") as first, np.load(folder / location / "latent.npz") as later:
            np.testing.assert_array_equal(first["obs_names"], later["obs_names"])
            np.testing.assert_allclose(first["X_concord"], later["X_concord"], atol=1e-6, rtol=1e-6)
    run("project_cells", *project, fail="already exists")
    names = folder / "full/features.txt"
    names.write_text("\n".join(reversed(names.read_text().splitlines())) + "\n")
    run("project_cells", *project[:-1], "wrong-genes", fail="does not match")
    print("Validated fallback, order, masks, compact mode, output safety, reload and projection.")


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / ".agents/skills/concord-process-dataset/scripts"
    with TemporaryDirectory() as temp:
        check(Path(temp), Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else default)
