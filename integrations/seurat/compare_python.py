"""Reference fit for validate.R using a separate Matrix Market export."""
import sys
from pathlib import Path

import anndata as ad
import concord as ccd
import numpy as np
from scipy.io import mmread

root = Path(sys.argv[1])
adata = ad.AnnData(X=mmread(root / "expression.mtx").T.tocsr().astype(np.float32))
adata.obs_names = (root / "cells.txt").read_text().splitlines()
adata.var_names = (root / "genes.txt").read_text().splitlines()
adata.obs["batch"] = (root / "batch.txt").read_text().splitlines()
model = ccd.Concord(
    adata, domain_key="batch", n_epochs=5, latent_dim=16, batch_size=32,
    seed=0, save_dir=None, device="cpu", num_workers=0, preload_dense=False
)
model.fit_transform(output_key="Concord", save_model=False)
reference = adata.obsm["Concord"]
observed = np.fromfile(root / "r.bin", dtype="<f8").reshape((80, 16), order="F")
np.testing.assert_allclose(reference, observed, rtol=1e-6, atol=1e-6)
print("PASS: direct Python comparison. Max absolute difference =", np.max(abs(reference-observed)))
