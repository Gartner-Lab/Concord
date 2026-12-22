---
name: concord-process-dataset
description: Inspect, fit or project a user's single-cell RNA-seq AnnData (.h5ad) with Gartner Lab CONCORD. Use for count-layer identification, feature and batch choices, local CPU or GPU fitting, quality checks, and projection into an existing concord-process-dataset fit. For installation, the generated demo or a Seurat R example use concord-quickstart.
---

# Process a dataset with CONCORD

Decide which values are counts, what variation should be retained, and how to assess the embedding. A request for advice or inspection stops before training. Use the supplied file and keep private data and local run records out of public reports. An assistant with file access may handle data differently from the local Python scripts.

Use `concord-sc` 1.1.0 or 1.1.1 (import `concord`), PyTorch and AnnData 0.11 or later. The scripts use public `anndata.io` readers and the 1.1.x training history and checkpoint IDs. See [installation](https://qinzhu.github.io/Concord_documentation/quickstart/). Run the examples below from the skill folder or resolve `scripts/` relative to this file. Substitute absolute paths and actual metadata names. Use a fresh directory for each output.

## 1. Inspect before fitting

```sh
python scripts/inspect_input.py cells.h5ad --json inspect.json
```

The inspector loads annotations and samples bounded portions of the matrices. Whole nonnegative values are consistent with counts. Confirm their provenance. `.raw.X` sometimes holds transformed data. Check the number and uniqueness of genes and cell IDs, technical groups, group sizes, missing values, shared states and memory. Add `--batch-key library run --label-key population` for columns the name heuristics might miss. Never choose a batch from its name alone.

- For counts in `X` use `--counts X`. For `layers["counts"]` use `--counts counts`. For `.raw.X` use `--counts raw`. The fit checks every value and each cell's total. Use `--allow-non-integer` only for confirmed fractional counts. Never round or re-normalize transformed values.
- If only log-normalized expression is available, skip this counts pipeline. Follow [the API recipes](references/api-recipes.md) for prepared expression, Seurat and direct Python projection.
- Choose an appropriate technical group or omit it. Check nesting, confounding, shared populations and rare batches with [the batch guide](references/choosing-the-batch.md). Explain any unresolved ambiguity. Ask a focused question if the design materially affects the fit and cannot be inferred.
- For data near memory limits, GPUs, cluster jobs or very large UMAPs, read [the large-data guide](references/large-datasets.md) first. These scripts fully load the selected input matrix. Do not infer permission to submit a cluster job from an inspection request.

## 2. Fit a baseline

```sh
python scripts/run_concord.py --input cells.h5ad --counts counts \
  --batch-key library --color-by cell_type --device cpu \
  --keep-input --output baseline
```

Omit `--batch-key` for a single dataset and omit `--color-by` if labels are unavailable. The example supplies labels only for plots and evaluation. Do not remove genes using label associations to improve a score.

- **Genes.** This workflow ranks up to 3,000 genes on raw counts with Seurat v3. Below 6,000 eligible genes it requests half unless `--n-features` is set. Use `--n-features 2000 --target-sum 10000` for the [PBMC3k tutorial](https://qinzhu.github.io/Concord_documentation/notebooks/pbmc_tutorial/) settings. These are workflow choices. The Python constructor itself uses all supplied genes by default.
- **Scale.** Compute each cell's total across all source genes, including genes excluded from ranking. Scale the selected columns to the median full-library total or `--target-sum`, then apply log1p once. See [API recipes](references/api-recipes.md) for masks and subsampling.
- **Batches.** `--feature-batch-key` ranks genes within batches. It defaults to pooled ranking. `--batch-key` controls training domains independently. If a within-batch Seurat v3 fit is unstable, CONCORD can retry pooled ranking and record a warning. Use `--batch-fallback raise` to require within-batch ranking. `--min-batch-size` filters groups during ranking only.
- **Duration.** Start with **15 epochs at every size**. The other initial settings are `--batch-size 256 --latent-dim 100 --seed 0`. Report actual optimizer steps from `run.json`. The number of cells divided by batch size can be misleading when training within domains. A small file alone is insufficient reason to extend training.
- **Reproducibility.** The scripts use zero loader workers, one CPU thread unless allocated or specified, and `legacy_verbose_sampling=False`. Use `--threads` for the allowed CPU allocation. Record device, versions, matrix scale, seed, ordered features, settings and warnings. Keep original inputs unchanged.

## 3. Check before interpreting

Read `run.json`, including `warnings` and actual `history`. Check the exit status, cell count, original barcode order, finite coordinates, training loss and accepted updates. Report a failure with the error and output path. A successful technical check says nothing by itself about biological validity.

- Compare the cosine nearest-neighbor fractions in the learned coordinates. Up to 20,000 cells are sampled with a fixed seed for comparable checks. Global random mixing excludes the cell itself. Under `within_cell_type`, both observed and expected fractions consider only same-type neighbors. Check coverage and per-type results. Cells without such neighbors have no conditional score.
- Inspect label preservation and batch mixing together. Same-label agreement can be circular when the labels were inferred from this expression matrix. Check independent annotations, rare groups and continuous structure where available. Inspect plots before describing them. UMAP is for display.
- If batch effects or stability matter, propose a matched comparison using the same prepared input. Run additional fits only within the requested scope and resource budget.

```sh
# Pooled control. Keep library as a diagnostic only.
python scripts/run_concord.py --prepared baseline/input.h5ad \
  --check-key library --color-by cell_type --device cpu --no-umap --output control

# Repeat the domain-aware baseline with a different seed.
python scripts/run_concord.py --prepared baseline/input.h5ad \
  --batch-key library --color-by cell_type --device cpu --seed 1 --no-umap --output repeat
```

If residual technical separation remains and relevant states are preserved, compare a longer fit such as `--epochs 30` or `--epochs 60` across the same seeds. Keep the 15-epoch baseline. More mixing can erase biology. A falling loss alone does not justify a longer fit. Avoid comparing losses across different batch compositions or objectives.

Report what was fitted, label and mixing checks, uncertainties and artifact locations. Never describe the fitted embedding as a lineage tree or the UMAP axes as biological time.

## 4. Reuse the fit

`embedding.h5ad` stores only requested metadata, `obsm["X_concord"]` and optional `obsm["X_concord_UMAP"]`. `latent.npz` stores `X_concord` and `obs_names`. `features.txt`, `model/` and `run.json` belong together. Keep the prepared matrix only if needed. `--no-umap` skips `plots/` and `umap.csv`. See the [API recipes](references/api-recipes.md) for attaching a result to AnnData and parameter choices.

```sh
python scripts/project_cells.py --run baseline --input query.h5ad \
  --counts counts --output projected
```

Load only a trusted successful run. This uses its checkpoint ID, ordered genes and normalization target, preserves query order and never refits. Check species, feature identifiers, measured gene universe and scale. Missing fitted genes stop projection by default. Zero imputation with `--fill-missing-genes` changes the input and requires scientific justification. Report any differences in gene sets and any imputation. Projection outputs are `embedding.h5ad`, `latent.npz` and `projection.json`. Separate UMAP fits on reference and query cells do not share axes.
