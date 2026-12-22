# CONCORD 1.1.x | API and parameter choices

Use for the Gartner Lab Python distribution `concord-sc` 1.1.0 or 1.1.1 or the separate Seurat 5 preview script. The Python import is `concord`. The R entry point is `RunCONCORD()`. These are local workflows. A request to try the software can be fulfilled on the example data alone.

## Choose an entry point

| Task | Call | Inspect |
| --- | --- | --- |
| Verify installation offline | `python -m concord.demo --output new-demo` | `summary.json`, `embedding_shape == [576, 100]`, `max_reload_error` and successful exit |
| Try public PBMC3k | `python -m concord.demo --dataset pbmc3k --output pbmc-demo` | 2,638 × 100, same-cell reload check. Scanpy may download two files. |
| Fit AnnData | `model = ccd.Concord(adata, input_feature=genes, device="cpu", num_workers=0, save_dir=out)` then `model.fit_transform(output_key="Concord")` | `adata.obsm["Concord"]`, `model.history` and `model.checkpoint_id`. The fit method returns None. |
| Reuse a trained model | `fitted = ccd.Concord.load(out, device="cpu", checkpoint_id=fit_id)` then `fitted.predict_adata(query, output_key="projected")` | `query.obsm["projected"]`. Keep all fitted features by name. Use the same preprocessing and trusted config/weights. |
| Fit Seurat in R | `obj <- RunCONCORD(obj, assay = "RNA")` | `Embeddings(obj, "concord")` and `obj[["concord"]]@misc`. The R preview stores no checkpoint. |

## Prepare the matrix once

- Python uses `import concord as ccd`. Supply cells × genes, unique feature names and stable cell IDs. Check whether `X` contains raw counts or transformed expression. Do not guess the scale from a layer name alone.
- For counts, `genes = ccd.ul.select_features(adata, n_top_features=2000, flavor="seurat_v3")` ranks genes before transformation. Supply `normalize_total=True, log1p=True` to the constructor for full-library preprocessing, or apply equivalent preprocessing once before the fit. The model defaults to all supplied genes and both flags False.
- For log-normalized input leave both flags False. Use an existing feature list or `flavor="seurat"` on suitable log-normalized data. Preserve the ordered list for projection and comparisons.
- Seurat uses normalized `data` or `data.*` layers and `VariableFeatures`. The script maps genes × cells into Python's orientation. Pass `features = genes` to select an explicit common set across layers. It does no additional normalization.

## Choose parameters from evidence

| Decision | Python | R | Guidance |
| --- | --- | --- | --- |
| Rank genes across batches | `select_features(..., batch_key="library")` | Select features in Seurat upstream | Optional. For unstable batch-aware Seurat v3 fits, the default `batch_fallback="pooled"` warns and retries with pooled cells. Record any warning. `"raise"` requires the original ranking. |
| Sample within technical batches | `domain_key="library"` | `batch = "library"` | Independently choose a complete label column. Omit for a single dataset. Check group sizes. With default within-domain sampling, fewer than four distinct cells cannot form an accepted minibatch. The R preview rejects undersized groups. |
| Target minibatch size | `batch_size=256` | `batch.size = 256` | Reduce if the training step runs out of memory. Changing this changes the contrastive samples. 32 is used for the small R demo. |
| Training length | `n_epochs=15` | `n.epochs = 15` | Start from the default for a first fit. The R example uses five epochs for speed. Inspect accepted batches and available loss history before increasing. |
| Embedding width | `latent_dim=100` | `latent.dim = 100` | Keep the default for a baseline. The small R demo uses 16. Take downstream dimensions from the actual output. |
| Repeatability | `seed=0` | `seed = 0` | Fix cell order, gene order, preprocessing, settings, device and versions for comparisons. A seed alone cannot guarantee identical coordinates across environments. |

## Check memory and output

- Start with sparse input and `preload_dense=False`. A dense float32 input alone costs about `4 × cells × selected genes` bytes, before workspace and outputs. Use `preload_dense=True` only if memory allows it. It can speed up CPU training.
- For very sparse in-memory float32 CSR/CSC on CPU, see the compact mask prerequisites before selecting `compact_masks=True`. For backed AnnData prefer CSR for row access. Chunking changes the sampling pool and training schedule. Metadata, feature selection and the full output may still require RAM. The R script requires in-memory data.
- Verify one finite row per input cell in the same order, expected width and nonempty training batches. Record version, settings, seed, input scale, selected features, batch field, warnings, artifact paths and any reload error. Preserve original files. Compare biological signal and batch mixing independently when evaluating integration. A UMAP or an example run alone cannot establish accuracy.

[Seurat setup](https://qinzhu.github.io/Concord_documentation/seurat/) · [Python API](https://qinzhu.github.io/Concord_documentation/api/main/) · [Constructor options](https://qinzhu.github.io/Concord_documentation/api/configuration/) · [Loader choices](https://qinzhu.github.io/Concord_documentation/quickstart/#choosing-a-loader)
