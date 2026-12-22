"""Prepare the public PBMC3k counts for the two Seurat examples. No model fitting."""
from pathlib import Path
import sys

import concord as ccd
import numpy as np
import scanpy as sc
from scipy.io import mmwrite


def simulate_batch(counts):
    """Reduce capture of a random subset of genes in half the cells."""
    rng = np.random.default_rng(42)
    sim = counts.copy()
    in_b = rng.permutation(sim.n_obs) < sim.n_obs // 2
    sim.obs["sim_batch"] = np.where(in_b, "B", "A")
    affected = rng.random(sim.n_vars) < 0.33

    # Work only on stored counts. A cell belongs to exactly one batch.
    X = sim.X.tocsr(copy=True)
    X.sort_indices()
    mask = np.repeat(in_b, np.diff(X.indptr)) & affected[X.indices]
    X.data[mask] = rng.binomial(X.data[mask].astype(int), 0.30)
    X.eliminate_zeros()
    sim.X = X
    return sim


def prepare(folder):
    raw = sc.datasets.pbmc3k()
    labels = sc.datasets.pbmc3k_processed().obs["louvain"]
    original = raw[labels.index].copy()
    if (original.shape != (2638, 32738) or not original.obs_names.is_unique
            or not original.var_names.is_unique or labels.isna().any()
            or not original.obs_names.equals(labels.index)):
        raise ValueError("Unexpected PBMC3k input. Check the two cached Scanpy datasets.")
    simulated = simulate_batch(original)
    (folder / "genes.txt").write_text("\n".join(original.var_names), encoding="utf-8")
    for name, data, key in (("original", original, None), ("simulated", simulated, "sim_batch")):
        genes = ccd.ul.select_features(
            data, n_top_features=2000, flavor="seurat_v3", batch_key=key,
        )
        (folder / f"{name}.txt").write_text("\n".join(genes), encoding="utf-8")
        mmwrite(str(folder / f"{name}.mtx"), data.X.T, field="integer", symmetry="general")
    meta = labels.rename("cell_type").to_frame()
    meta["sim_batch"] = simulated.obs["sim_batch"]
    meta.to_csv(folder / "cells.csv", index_label="barcode")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
