# Working with the CONCORD 1.1.x API

The distribution is `concord-sc`. Import it as `concord`. [Constructor defaults as JSON](https://qinzhu.github.io/Concord_documentation/downloads/concord-parameters.json) and [the Python API](https://qinzhu.github.io/Concord_documentation/api/main/) describe the library. The scripts add their own defaults for feature selection, normalization, loading, logging and output keys.

## Choose one preprocessing path

**Raw counts.** In the CLI, `--n-features 2000 --target-sum 10000` follows the [PBMC3k example](https://qinzhu.github.io/Concord_documentation/notebooks/pbmc_tutorial/). For other datasets the CLI defaults to up to 3,000 genes and the median full-library size. Compare alternative feature counts using the same input and seeds. Keep label information out of ranking. Optional `--gene-mask-column eligible` requires a complete boolean column in the selected matrix's `var`. `--exclude-genes-regex '^(mt-|MT-)'` restricts ranking when biologically justified. Both preserve full-library totals. Avoid automatic removal of gene programs of interest.

**Already log-normalized.** Only for confirmed log-normalized, unscaled expression with unique gene and cell names. For an existing ordered list, pass it directly. Otherwise the `seurat` flavor accepts log-normalized input. Never feed this matrix through the CLI's count normalization.

```python
from pathlib import Path
import concord as ccd
import numpy as np

# adata.X contains log-normalized values, with cells in rows.
assert adata.obs_names.is_unique and adata.var_names.is_unique
genes = ccd.ul.select_features(adata, n_top_features=2000, flavor="seurat")
out = Path("new-model")
out.mkdir(exist_ok=False)
model = ccd.Concord(
    adata, input_feature=genes, normalize_total=False, log1p=False,
    n_epochs=15, batch_size=256, latent_dim=100, num_workers=0,
    device="cpu", seed=0, save_dir=out, legacy_verbose_sampling=False,
)
model.fit_transform(output_key="Concord")
z = adata.obsm["Concord"]
assert z.shape == (adata.n_obs, 100) and np.isfinite(z).all()
print(model.checkpoint_id, sum(h["train_batches"] for h in model.history))
```

The example pools cells. Add `domain_key="library"` only when the column is a suitable technical grouping. For a Python fit outside this skill's CLI, use the Python projection API directly with the same input scale, all fitted genes and a trusted checkpoint pair.

```python
fitted = ccd.Concord.load(out, checkpoint_id=model.checkpoint_id, device="cpu")
fitted.predict_adata(query, output_key="projected")
assert query.obsm["projected"].shape == (query.n_obs, 100)
```

**Seurat 5.** For an R object, use the [R tutorial](https://qinzhu.github.io/Concord_documentation/seurat/). The separate `RunCONCORD.R` script takes normalized `data` layers and Seurat variable features. `batch` controls sampling. It returns a `concord` reduction and saves no projection checkpoint. Use the [exchange tutorial](https://qinzhu.github.io/Concord_documentation/notebooks/seurat_anndata_conv/) when full AnnData conversion is needed.

## Compare one parameter at a time

- Start from 15 epochs. The default scheduler multiplies the learning rate by 0.97 after each trained chunk and again at epoch end. For ordinary single-chunk training the next rate is `0.01 * 0.97 ** (2 * epochs)`. Extending a fit to 40 epochs leaves about 8.7% of the initial rate. Read `lr`, `next_lr`, `train_rows` and `train_batches` for what happened.
- Keep 100 coordinates as a baseline. Use `--latent-dim` to compare smaller representations. Inspect label preservation and rare groups. A two-dimensional plot cannot determine the best width.
- `--batch-size` changes how many negative examples are available and can change the update count. A smaller minibatch is a memory intervention with statistical consequences.
- For sparse expression inspect how much signal survives masking before testing lower `element_mask_prob` or `feature_mask_prob`. Hold `clr_temperature` fixed when comparing sampling strategies. `clr_beta=1` uses hard-negative weighting and `clr_beta=0` disables it. Example syntax is `--concord-option clr_beta=0`. Use JSON values. The CLI accepts a subset of constructor settings so reserved preprocessing and checkpoint arguments cannot be overwritten.
- Keep `p_intra_knn=0` for the baseline. For neighborhood sampling, supply a meaningful neighbor basis through the [Python parameter tutorial](https://qinzhu.github.io/Concord_documentation/notebooks/parameter_guidance/) and use `train_frac=1.0`. For validation, vary `train_frac` separately and check that each split supports the sampler.

## Attach a CLI result to the source object

The script's `X_concord` key differs from the tutorial's `Concord`. The small `embedding.h5ad` contains no expression. Verify barcode order before assigning the result to an existing AnnData object. Avoid overwriting prior coordinates.

```python
import numpy as np
import scanpy as sc

with np.load("baseline/latent.npz", allow_pickle=False) as saved:
    assert np.array_equal(saved["obs_names"], adata.obs_names.to_numpy())
    assert "X_concord" not in adata.obsm
    adata.obsm["X_concord"] = saved["X_concord"]
sc.pp.neighbors(adata, use_rep="X_concord", metric="cosine", key_added="concord_neighbors")
```

Compare labels or markers independently from mixing. When interpreting a time course, distances and local neighborhoods are descriptive. Verify temporal direction against recorded time or independent evidence.
