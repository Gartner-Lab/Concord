# Run CONCORD from Seurat

`RunCONCORD()` takes a Seurat object and returns it with a [DimReduc](https://satijalab.github.io/seurat-object/reference/CreateDimReducObject.html) named `concord`. It uses the Python implementation in [concord-sc](https://pypi.org/project/concord-sc/1.1.0/) and runs locally. The only file needed for the function is `RunCONCORD.R`.

## Two runs on PBMC3k

Use Seurat 5 with `SeuratObject`, `Matrix` and `jsonlite` in R. Point the function at a Python environment containing PyTorch and CONCORD. For a fresh environment on macOS or Linux, the following commands run in a terminal from this directory.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.5.1 concord-sc==1.1.0
```

In R, set the working directory to the folder containing this example. Keep the path to the environment's own interpreter, including `.venv`.

```r
options(concord.python = file.path(getwd(), ".venv/bin/python"))
source("example.R")
Embeddings(pbmc, "concord")[1:4, 1:4]
```

The first run downloads two public Scanpy files into the local data cache. The example starts from the same 2,638 barcodes and counts as the [Python tutorial](https://qinzhu.github.io/Concord_documentation/notebooks/pbmc_tutorial/). Both fits use 2,000 genes, 15 epochs, 100 dimensions and seed 0. `LoadPBMC3k()` in `pbmc3k.R` calls `prepare_pbmc3k.py` to obtain counts, labels and feature lists. It builds Seurat objects and normalizes over all genes to 10,000 before log1p. Gene names follow Seurat's underscore-to-dash convention.

1. **Original sample.** `pbmc <- RunCONCORD(inputs$original)` uses one sample. Inspect `original_plot` for the eight reference annotations.
2. **Simulated technical effect.** A seeded split assigns each cell once to A or B. A random 33% of genes are affected in B, with each count retained with probability 0.30. This is a teaching example based on one sample. The script ranks genes within simulated batches on counts, then uses `RunCONCORD(sim, batch = "sim_batch")`. The `comparison` plot shows UMAPs of 30 PCs and 100 CONCORD coordinates for the same simulated cells, colored by batch and cell type.

The `scores` table checks 30 cosine neighbors per cell, excluding self. Read the fraction sharing a cell-type annotation alongside the fraction sharing a batch among same-type pairs. A value near 50% for the latter is appropriate for this random split. Real batch proportions vary. Changing from PCA to CONCORD changes the representation, so the figures alone cannot isolate the batch argument. The exact neighbor check allocates a square matrix and is specific to this small example.

In a noninteractive R session, use `ggplot2::ggsave("comparison.png", comparison, width = 10.75, height = 9.7)` after sourcing `example.R` to save the four panels.

### Offline check

For a quick test without a data download, run `source("smoke_test.R")` in a fresh R session. This uses [Seurat's pbmc_small](https://satijalab.github.io/seurat-object/reference/pbmc_small.html) with 80 cells and 20 variable genes. The `groups` field illustrates sampling. It has no verified technical meaning. The two panels use one UMAP and eight reference labels matched by barcode after fitting. Reserve this check for testing setup.

### Where the labels come from

`pbmc_small_cell_types.csv` is an 80-row subset of the [Scanpy PBMC3k annotations](https://scanpy.scverse.org/en/stable/tutorials/basics/clustering-2017.html) for the [10x Genomics PBMC3k dataset](https://www.10xgenomics.com/datasets/3-k-pbm-cs-from-a-healthy-donor-1-standard-1-1-0) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We removed the terminal `-1` from the public barcodes, matched the Seurat cells, renamed the column and sorted by barcode. All 80 barcodes and all 230 genes in the example matched the original counts in `scanpy.datasets.pbmc3k()`. These expression-derived annotations are a visual reference. Never reuse this barcode table on a different sample.

If Python is already configured, use `options(concord.python = "/absolute/path/to/python")` or set the `CONCORD_PYTHON` environment variable. An explicit `python =` argument takes priority. Otherwise the default is `python` on your PATH. On Windows use the environment's `Scripts/python.exe`. The wrapper also accepts the 1.1.1 preview wheel. This preview has been tested on macOS with CPU PyTorch.

## Use your own Seurat object

```r
library(Seurat)
source("RunCONCORD.R")

# Skip the next two lines if the RNA assay is already prepared.
obj <- NormalizeData(obj, assay = "RNA")
obj <- FindVariableFeatures(obj, assay = "RNA", nfeatures = 2000)

# Use batch = NULL for a single sample or pooled training.
obj <- RunCONCORD(obj, assay = "RNA", batch = "orig.ident")
dims <- seq_len(ncol(Embeddings(obj, "concord")))
obj <- FindNeighbors(obj, reduction = "concord", dims = dims,
                     graph.name = c("concord_nn", "concord_snn"))
obj <- RunUMAP(obj, reduction = "concord", dims = dims,
               reduction.name = "concord.umap", reduction.key = "cUMAP_")
DimPlot(obj, reduction = "concord.umap", group.by = "orig.ident")
if ("cell_type" %in% colnames(obj[[]])) {
    DimPlot(obj, reduction = "concord.umap", group.by = "cell_type")
}
```

Choose a metadata column that represents technical batches. Do not assume that `orig.ident` represents batch for every dataset. The separate graph and UMAP names preserve existing results with Seurat's default names. For clustering, `FindClusters(obj, graph.name = "concord_snn")` uses the new graph and updates active cluster identities.

## What gets passed to Python

- `assay` defaults to `"RNA"`. The function reads normalized `data` or `data.*` layers, including split Seurat v5 layers. Each cell must appear exactly once. It leaves your layers intact and returns coordinates in the original barcode order.
- `features` defaults to the assay's variable features. Pass an ordered character vector to choose genes, for example `features = rownames(obj[["RNA"]])` for all genes if present in every layer. The wrapper does no extra normalization, scaling or gene selection.
- `batch` defaults to `NULL`. A column name supplies CONCORD's `domain_key` for sampling. This is independent of how you selected variable features. The default sampler needs at least four distinct cells per group. The function reports undersized groups so you can choose whether pooling is appropriate.
- Defaults are `n.epochs = 15`, `latent.dim = 100`, `batch.size = 256`, `seed = 0` and `device = "cpu"`. For a second fit choose a fresh pair such as `reduction.name = "concord2"` and `reduction.key = "CONCORD2_"`.
- Inspect `obj[["concord"]]@misc` for training settings, ordered features, layer names, version and accepted batch counts. The reduction contains ordinary R values and can be saved with `saveRDS()`. This preview fits an embedding and saves no model checkpoint.

## Memory and temporary storage

Python runs in a separate process to isolate the R and PyTorch native libraries. You do not need `reticulate` or `rpy2`. The wrapper writes only the selected expression data, cell and gene names, optional batch labels and settings to a private local temporary directory. It reads back the embedding and a small training summary. The directory is removed on normal return or a handled error.

For sparse `dgCMatrix` inputs, the transfer preserves sparsity by interpreting the original column pointers and row indices as a transposed CSR matrix. Values use float32. Dense numeric matrices are also supported. R and Python each need memory for the selected data, and the temporary directory needs free space. For disk-backed datasets that cannot fit in RAM use the Python backed-data workflow. The R wrapper does not stream BPCells or HDF5 layers.

## Reproduce the checks

Run `source("validate.R")` from this folder after selecting Python. This offline check uses `smoke_test.R` and `compare_python.py` for a direct Python fit from an independent Matrix Market export. It checks numerical agreement, cell order, preservation of the original object, split versus joined layers, dense input, invalid inputs, saved embeddings and the Seurat graph and UMAP workflow. Use a fresh R session because the test sets numerical thread limits.

Tested with R 4.4.2, Seurat 5.3.0, SeuratObject 5.1.0, Python 3.12.2, PyTorch 2.5.1 and concord-sc 1.1.0. The [Seurat tutorial](https://qinzhu.github.io/Concord_documentation/seurat/) includes the script as a separate download from the Python package.
