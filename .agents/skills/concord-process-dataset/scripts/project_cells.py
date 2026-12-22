#!/usr/bin/env python
"""Project new count profiles with a trusted CONCORD dataset skill checkpoint."""
import argparse
import json
from pathlib import Path
import time

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from dataset_io import count_matrix, device_for, gene_digest, new_folder, normalize, read_counts, stop


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path, help="trusted, successful run_concord.py output")
    p.add_argument("--input", required=True, help="new cells with raw counts")
    p.add_argument("--output", required=True, help="new directory")
    p.add_argument("--counts", default="X", help="X, raw for raw.X, or a layer name")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    p.add_argument("--allow-non-integer", action="store_true", help="accept confirmed fractional counts")
    p.add_argument("--fill-missing-genes", action="store_true",
                   help="explicitly impute absent fitted genes with zeros. This changes the projection.")
    args = p.parse_args()
    import concord as ccd

    start = time.monotonic()
    report = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    if report.get("status") != "ok" or not report.get("checkpoint_id"):
        stop("Expected a successful fit with a recorded checkpoint ID.")
    if ccd.__version__ != report["environment"]["concord"]:
        stop("Use the same concord-sc version as the original run.")
    features = (args.run / "features.txt").read_text(encoding="utf-8").splitlines()
    target = report["prepare"]["normalize_target"]
    data = read_counts(args.input, args.counts)
    x, totals = count_matrix(data, args.allow_non_integer)
    positions = data.var_names.get_indexer(features)
    missing = [g for g, i in zip(features, positions) if i < 0]
    if missing and (not args.fill_missing_genes or len(missing) == len(features)):
        stop(f"{len(missing)} of {len(features)} fitted genes missing. Check annotation and IDs. First: {missing[:5]}")
    different = gene_digest(data.var_names) != report["prepare"]["gene_set_sha256"]
    if different:
        print("Warning: gene sets differ. Library totals use all available query genes and may not be comparable.")
    present = positions >= 0
    values = normalize(x, totals, target, positions[present])
    if missing:
        print(f"Warning: imputing zeros for {len(missing)} missing fitted genes.")
        expansion = sp.csr_matrix((np.ones(present.sum(), dtype=np.float32),
                                   (np.arange(present.sum()), np.flatnonzero(present))),
                                  shape=(int(present.sum()), len(features)))
        values = values @ expansion
    if not values.nnz:
        stop("No expression in the fitted features.")
    query = ad.AnnData(X=values, obs=data.obs.copy(), var=pd.DataFrame(index=features))
    device, gpu = device_for(args.device)
    model = ccd.Concord.load(args.run / "model", device=device, checkpoint_id=report["checkpoint_id"])
    if list(model.config.input_feature) != features or model.config.normalize_total or model.config.log1p:
        stop("The checkpoint does not match the saved features and preprocessing.")
    model.predict_adata(query, output_key="X_concord")
    z = np.asarray(query.obsm["X_concord"], dtype=np.float32)
    if (z.shape != (data.n_obs, report["embedding_shape"][1]) or not query.obs_names.equals(data.obs_names)
            or not np.isfinite(z).all()):
        stop("Invalid projected shape, cell order or values.")
    out = new_folder(args.output)
    np.savez_compressed(out / "latent.npz", X_concord=z, obs_names=query.obs_names.to_numpy().astype(str))
    ad.AnnData(obs=pd.DataFrame(index=query.obs_names), obsm={"X_concord": z},
               shape=(len(z), 0)).write_h5ad(out / "embedding.h5ad")
    summary = dict(run=str(args.run), input=args.input, cells=len(z), embedding_shape=list(z.shape),
                   counts=args.counts, allow_non_integer=args.allow_non_integer, device=device, gpu=gpu,
                   normalize_target=target, fitted_genes=len(features), full_gene_set_changed=different,
                   missing_genes_filled=missing, checkpoint_id=model.checkpoint_id,
                   concord=ccd.__version__, seconds=round(time.monotonic() - start, 3))
    (out / "projection.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Projected {z.shape[0]:,} cells into {z.shape[1]} dimensions in {out}")


if __name__ == "__main__":
    main()
