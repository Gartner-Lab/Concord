---
name: concord
description: Install and run Gartner Lab CONCORD (concord-sc) for single-cell analysis in Python or R. Use for example datasets, Seurat, AnnData inspection, feature and batch choices, embedding quality checks, or projecting new cells with a saved fit.
---

# Run CONCORD

Use the `concord-sc` distribution, imported as `concord`. Resolve paths below from this skill folder. Choose the requested task. A plan or inspection ends before training. Keep data and run records local, preserve inputs and use fresh output paths.

| Request | How to proceed |
| --- | --- |
| Install, verify, or try CONCORD | Follow [setup and Python examples](references/examples.md). The default demo generates its data locally. PBMC3k may download data. |
| Learn batch integration | Follow the two-run [PBMC3k walkthrough](references/examples.md#pbmc3k-integration-in-python) in Python or [Seurat](references/examples.md#r-and-seurat-5) in R. |
| Work in R | Follow [Seurat 5](references/examples.md#r-and-seurat-5) for the bundled example or an existing object. |
| Choose settings or explain the API | Read [parameters](references/api.md) and, for prepared expression or direct Python prediction, [API recipes](references/api-recipes.md). |
| Inspect or fit an AnnData file | Follow [the dataset workflow](references/dataset.md). Identify the counts source and confirm its scale before preprocessing. |
| Project new cells | For a run with `run.json` follow [reuse the fit](references/dataset.md#4-reuse-the-fit). For a direct Python checkpoint follow [API recipes](references/api-recipes.md). Load only trusted checkpoints. Preserve gene identities, scale and cell order. |
| Handle large data or choose a device | Check [memory and compute](references/large-datasets.md) before loading the matrix or scheduling work. |

For a user's dataset, separate technical sampling from gene ranking and evaluation. Read [batch selection](references/choosing-the-batch.md) when populations and technical groups may be confounded. Start with 15 epochs unless the task specifies otherwise. Both PBMC3k tutorial fits use 15 epochs. The offline checks use shorter fits. Keep cell-type labels for visualization and diagnostics.

Report the version, settings, evidence that the run succeeded, warnings and output paths. Check the learned coordinates before interpreting UMAP. Explain what the available labels can establish.
