# CONCORD

**Contrastive Learning for Cross-domain Reconciliation and Discovery**

Qin Zhu · Gartner Lab, UCSF

Learn a shared representation of single cells across experiments, then use the same encoder to project new cells in Python. With AnnData, CONCORD writes coordinates to `adata.obsm["Concord"]`.

**CONCORD now supports R and Seurat 5.** The [RunCONCORD() preview](https://qinzhu.github.io/Concord_documentation/seurat/) adds a `concord` reduction to your Seurat object. It uses the same Python encoder through a separate, downloadable R script.

[Documentation](https://qinzhu.github.io/Concord_documentation/) · [Paper](https://doi.org/10.1038/s41587-025-02950-z) · [Tests](https://github.com/Gartner-Lab/Concord/blob/v1.1.0/tests/README.md) · [Report an issue](https://github.com/Gartner-Lab/Concord/issues)

## What's new in 1.1.1

Version 1.1.1 packages the R and Seurat interface and one AI skill with the Python distribution. The training code and 15-epoch default are unchanged from 1.1.0. In a standard virtual environment, find the companion files under `share/concord-sc/seurat/` and `share/concord-sc/skills/concord/`. Copy the example or skill folder to your project before running it. Direct downloads also work with 1.1.0.

## CPU performance vs v1.0.13

**AI-enhanced CPU performance.** AI-assisted engineering improved batch loading, masking and contrastive loss computation while preserving the published learning objective. Training runs locally. No AI assistant or API key is required.

| Preloaded CPU benchmark, v1.1.0 vs v1.0.13 | Result |
| --- | ---: |
| Speedup | **1.50×** |
| Elapsed time reduction | **33.3%** |
| Peak process memory reduction | **11.8%** |
| Byte-identical embeddings | **5 of 5** |

Medians of five paired runs on Apple silicon, one CPU thread, 4,096 simulated cells × 2,000 features, five epochs and `preload_dense=True`. The measurement includes fitting, checkpoint saving and prediction. Peak memory varied and increased in one pair. These results are specific to this workload. [See the measurements and reproduce the benchmark](https://github.com/Gartner-Lab/Concord/blob/v1.1.0/benchmarks/README.md).

Also new in 1.1.0 are per-epoch training history, checkpoint IDs, query feature alignment, optional compact masks and a warning with a pooled retry for unstable batch-aware gene selection.

## Run CONCORD in R with Seurat

[Follow the R tutorial](https://qinzhu.github.io/Concord_documentation/seurat/) · [Download the example](https://qinzhu.github.io/Concord_documentation/downloads/CONCORD-Seurat.zip) · [View the R source](integrations/seurat/RunCONCORD.R)

Unzip the example and open the folder in R with Seurat 5 installed. Select a Python environment containing PyTorch and `concord-sc` 1.1.0 or 1.1.1. The [setup guide](https://qinzhu.github.io/Concord_documentation/seurat/#setup) shows how to create one.

```r
library(Seurat)
source("RunCONCORD.R")
source("pbmc3k.R")
inputs <- LoadPBMC3k()  # downloads public data on first use

pbmc <- RunCONCORD(inputs$original)
sim <- RunCONCORD(inputs$simulated, batch = "sim_batch")
dim(Embeddings(sim, "concord"))  # 2638 100
```

Alternatively, run `source("example.R")` for the complete two-run [PBMC3k tutorial](https://qinzhu.github.io/Concord_documentation/seurat/#fit). Fit the original sample, then integrate two simulated batches and compare PCA and CONCORD by batch and cell type. Both fits use 15 epochs. The [Python notebook](https://qinzhu.github.io/Concord_documentation/notebooks/pbmc_tutorial/) uses the same split. For an offline setup check, run `source("smoke_test.R")` on the 80 cells included with Seurat.

For your own data, use normalized RNA and variable features. Supply a technical batch column or omit `batch` for pooled training. The preview supports in-memory sparse or dense input, including split Seurat 5 layers. Use Python for disk-backed data and checkpoint projection.

## Try CONCORD with an AI assistant

[Download the CONCORD skill](https://qinzhu.github.io/Concord_documentation/downloads/concord.zip) for installation, Python and Seurat examples, AnnData inspection, fitting and projection. Unzip the `concord` folder into `.agents/skills/` in your project, or use the copy in this checkout. Ask `$concord` to run the demo or inspect a file. The dataset workflow starts at 15 epochs and keeps gene ranking, batch sampling and evaluation separate.

[Run CONCORD with AI](https://qinzhu.github.io/Concord_documentation/assistant/) has example prompts and [parameter guidance](https://qinzhu.github.io/Concord_documentation/downloads/concord-api.txt). You can also paste this prompt into a coding assistant with local terminal access.

> Install Gartner Lab’s CONCORD 1.1.1 (concord-sc) in a fresh Python 3.12 environment with CPU PyTorch. Use the supplied checkout or wheel, or the exact PyPI version if available. Verify the installed version. Run python -m concord.demo in a fresh folder using only generated data. Show me embedding.png, confirm the 576 × 100 embedding and checkpoint reload, and tell me where the results are saved. If 1.1.1 is unavailable, ask me for the checkout or wheel.

## Installation

Start in a fresh Python 3.12 environment. Install [PyTorch for your platform](https://pytorch.org/get-started/locally/) first, then install `concord-sc` and try the example. For the 1.1.1 preview, replace the PyPI installation line below with `python -m pip install .` from this checkout or install the local wheel.

```sh
python -m pip install torch==2.5.1
python -m pip install concord-sc==1.1.0
python -m pip check
python -m concord.demo
```

The offline example fits 512 generated cells, reloads a checkpoint and projects 64 new cells. Open `concord-demo/embedding.png` to see the result. The directory also contains `cells.h5ad`, `summary.json` and the saved model. For another run, choose a new directory with `--output`.

To try real data, run `python -m concord.demo --dataset pbmc3k --output pbmc-demo`. Scanpy may download two public example files. This fit uses 2,638 annotated cells.

If your package index does not have 1.1.0 yet, install the [tagged source](https://github.com/Gartner-Lab/Concord/tree/v1.1.0) with `python -m pip install https://github.com/Gartner-Lab/Concord/archive/refs/tags/v1.1.0.zip`. For a local checkout, use `python -m pip install .` from the directory containing `setup.py`. For a wheel, use `python -m pip install path/to/concord_sc-1.1.0-py3-none-any.whl`.

Check `python -c "import concord; print(concord.__version__, concord.__file__)"` if a command is missing. [PyPI 1.0.13](https://pypi.org/project/concord-sc/1.0.13/) predates this demo.

The default training path requires no FAISS installation. For CPU neighbor sampling with FAISS, use `python -m pip install '.[faiss]'` from the checkout. The `optional` extra includes `gseapy` and `rpy2` for enrichment and calling R from Python. The Seurat interface runs Python from R and requires neither extra.

## Select genes and fit PBMC3k

The first run downloads the original PBMC3k counts and a processed copy with cluster labels through Scanpy. Align the two by cell ID. The processed object's `.raw.X` already contains transformed values. Use the original counts for Seurat v3 feature selection. Normalize across the full gene set and apply the log transform once.

```python
import concord as ccd
import scanpy as sc

counts = sc.datasets.pbmc3k()
labels = sc.datasets.pbmc3k_processed().obs[["n_genes", "louvain"]]
adata = counts[labels.index].copy()
adata.obs = labels.copy()

genes = ccd.ul.select_features(adata, n_top_features=2000, flavor="seurat_v3")
sc.pp.normalize_total(adata, target_sum=10_000)
sc.pp.log1p(adata)

model = ccd.Concord(
    adata, input_feature=genes, device="cpu", preload_dense=True,
    num_workers=0, seed=0, save_dir="pbmc_model",
)
model.fit_transform(output_key="Concord")
print(adata.obsm["Concord"].shape)  # (2638, 100)
ccd.ul.run_umap(adata, source_key="Concord", result_key="Concord_UMAP", random_state=0)
ccd.pl.plot_embedding(adata, basis="Concord_UMAP", color_by=["louvain"], ncols=1)
```

## Integrate multiple batches

For a reference with a complete `obs["batch"]` column, make two independent choices.

- Pass `batch_key="batch"` to `select_features` to combine within-batch gene rankings. By default both 1.1.0 and 1.0.13 pool cells. Only 1.1.0 accepts a batch key.
- Pass `domain_key="batch"` to `Concord` to control which cells the model samples together during training. This still applies if gene selection falls back to pooling.

If a small or nearly constant batch prevents a Seurat v3 variance fit, 1.1.0 warns and retries once on the same filtered sample with pooled cells. Set `batch_fallback="raise"` to require batch-aware ranking. Check the warning and save the returned feature list for reproducibility.

Version 1.1.0 also filters genes detected in fewer than ten sampled cells by default. Set `min_cells=0` to disable this filter. For inputs above 100,000 cells 1.0.13 automatically samples 50,000. Version 1.1.0 uses all cells unless you set `subsample_frac`. The published positional argument order is preserved. Pass the new options by keyword.

## Train and reuse an encoder offline

Here we train on 512 synthetic cells, save the fit and project 32 new cells. The query columns are deliberately reversed. CONCORD looks up each feature by name and preserves query cell order.

```python
import anndata as ad
import numpy as np
from concord import Concord

rng = np.random.default_rng(42)
cells = ad.AnnData(rng.random((544, 64), dtype=np.float32))
reference = cells[:512].copy()
query = cells[512:, ::-1].copy()

model = Concord(reference, device="cpu", n_epochs=2, preload_dense=True, save_dir="demo_model")
model.fit_transform(output_key="Concord")
print(model.history[-1]["train_loss"], model.checkpoint_id)

restored = Concord.load("demo_model", device="cpu", checkpoint_id=model.checkpoint_id)
restored.predict_adata(query, output_key="projected")
print(query.obsm["projected"].shape)  # (32, 100)
```

For real data, prepare the reference and query with the same preprocessing. Give each feature a unique name and include all fitted features in the query. Keep the matching configuration and weights together, and record the checkpoint ID to reload that fit in another session. Load only trusted checkpoints. Save `model.history` separately if you need it after reloading.

### Choosing a loader

- Leave `preload_dense=False` to fetch batches on demand. Row-oriented CSR is a good starting point for sparse data. Backed CSC row reads can load the whole matrix.
- For CPU training, `preload_dense=True` can reduce batch preparation time. Allow at least four bytes per cell per selected feature for the dense tensor, plus the input, training workspace and results.
- For very sparse, preprocessed float32 CSR or CSC in memory, try `compact_masks=True` with CPU HCL, zero workers, no kNN sampling, no covariates, no importance mask and no auxiliary heads. Keep preloading and chunking off. Each view still uses a dense projection.
- `chunked=True` samples within chunks. Chunk size can change the batches and the number of optimizer and scheduler steps. Feature selection, metadata and the complete output embedding can still require considerable RAM.

## Citation and license

Zhu Q, Jiang Z, Zuckerman B, Weinberger L, Thomson M, Gartner ZJ. [Revealing a coherent cell-state landscape across single-cell datasets with CONCORD](https://doi.org/10.1038/s41587-025-02950-z). *Nature Biotechnology* (2026).

CONCORD is distributed under the [MIT license](https://github.com/Gartner-Lab/Concord/blob/main/LICENSE.md).
