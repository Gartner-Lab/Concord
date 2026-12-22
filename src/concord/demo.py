"""Run a small CONCORD example with `python -m concord.demo`."""
import argparse
import json
from pathlib import Path

from . import __version__


def _synthetic():
    """Generate three expression patterns, then reserve an independent query."""
    import anndata as ad
    import numpy as np

    rng = np.random.default_rng(42)
    labels = rng.integers(0, 3, size=576)
    rates = np.full((3, 64), 0.35)
    for group in range(3):
        rates[group, 15 * group:15 * (group + 1)] += 2.5
    data = ad.AnnData(rng.poisson(rates[labels]).astype("float32"))
    data.obs_names = [f"cell_{i}" for i in range(data.n_obs)]
    data.var_names = [f"gene_{i}" for i in range(data.n_vars)]
    data.obs["group"] = np.array(["Group A", "Group B", "Group C"])[labels]
    return data, 512, None


def _pbmc():
    """Align the original count matrix with Scanpy's annotated PBMC3k cells."""
    import scanpy as sc
    from . import ul

    counts = sc.datasets.pbmc3k()
    labels = sc.datasets.pbmc3k_processed().obs["louvain"]
    data = counts[labels.index].copy()
    data.obs["group"] = labels
    genes = ul.select_features(data, n_top_features=2000, flavor="seurat_v3")
    return data, data.n_obs, genes


def _plot(data, basis, output):
    from matplotlib.figure import Figure

    colors = ["#305ad9", "#ea6474", "#008871", "#9154cb",
              "#c87700", "#238aac", "#955c3c", "#676780"]
    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    coords = data.obsm[basis]
    for i, label in enumerate(sorted(data.obs["group"].unique())):
        selected = (data.obs["group"] == label).to_numpy()
        ax.scatter(*coords[selected].T, s=14, alpha=0.8, linewidths=0,
                   color=colors[i % len(colors)], label=label)
    ax.set(xlabel=f"{basis} 1", ylabel=f"{basis} 2")
    ax.set_title("CONCORD   /   " + f"{data.n_obs:,} cells", loc="left", pad=14)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)


def run_demo(output, dataset="synthetic"):
    """Fit, verify a saved encoder and write one self-contained result directory."""
    import numpy as np
    import scanpy as sc
    import torch
    from . import Concord, ul

    if dataset not in ("synthetic", "pbmc3k"):
        raise ValueError("Choose synthetic or pbmc3k.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new --output directory. {output} already exists.")
    generated = dataset == "synthetic"
    data, n_train, genes = _synthetic() if generated else _pbmc()
    sc.pp.normalize_total(data, target_sum=10_000)
    sc.pp.log1p(data)
    output.mkdir(parents=True)
    reference = data[:n_train].copy() if generated else data
    model = Concord(
        reference, input_feature=genes, save_dir=output / "model", device="cpu",
        n_epochs=3 if generated else 15, preload_dense=True, num_workers=0, seed=0,
    )
    model.fit_transform()
    restored = Concord.load(output / "model", checkpoint_id=model.checkpoint_id, device="cpu")
    if generated:
        # Test order alignment with a query that the encoder never saw during fitting.
        query = data[n_train:].copy()
        model.predict_adata(query, output_key="expected")
        expected = query.obsm["expected"]
        reordered = query[:, ::-1].copy()
        restored.predict_adata(reordered, output_key="projected")
        projected = reordered.obsm["projected"]
        data.obsm["Concord"] = np.vstack([reference.obsm["Concord"], projected])
    else:
        expected = reference.obsm["Concord"]
        restored.predict_adata(reference, output_key="projected")
        projected = reference.obsm.pop("projected")
    z = data.obsm["Concord"]
    if z.shape != (data.n_obs, 100) or not np.isfinite(z).all():
        raise RuntimeError("Unexpected or nonfinite embedding.")
    np.testing.assert_allclose(projected, expected, rtol=1e-5, atol=1e-6)
    data.obs["split"] = np.where(np.arange(data.n_obs) < n_train, "reference", "query")
    if generated:
        basis = "PC"
        ul.run_pca(data, source_key="Concord", result_key=basis, n_pc=2, random_state=0)
    else:
        basis = "UMAP"
        ul.run_umap(data, source_key="Concord", result_key=basis, random_state=0)
    _plot(data, basis, output / "embedding.png")
    data.write_h5ad(output / "cells.h5ad")
    report = {
        "concord_version": __version__, "torch_version": str(torch.__version__),
        "dataset": dataset, "device": "cpu", "reference_cells": n_train,
        "query_cells": data.n_obs - n_train, "embedding_shape": list(z.shape),
        "epochs": len(model.history), "checkpoint_id": model.checkpoint_id,
        "max_reload_error": float(np.max(np.abs(projected - expected))),
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train and reload a small CONCORD encoder on CPU.")
    parser.add_argument("--dataset", choices=["synthetic", "pbmc3k"], default="synthetic",
                        help="Use generated data (default) or download the public PBMC3k example.")
    parser.add_argument("--output", type=Path, default=Path("concord-demo"),
                        help="New directory for the results (default: concord-demo).")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    try:
        summary = run_demo(args.output, args.dataset)
    except FileExistsError as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))
    print(f"Reload verified. Results saved in {args.output.resolve()}")


if __name__ == "__main__":
    main()
