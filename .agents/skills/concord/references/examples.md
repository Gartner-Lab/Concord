# Install CONCORD and run examples

## Set up

1. Use an isolated environment. Python 3.12 is a tested choice. Keep the same interpreter for pip, verification and the demo. For example, create a new environment with `python3.12 -m venv .venv-concord` and use `.venv-concord/bin/python` (Windows `.venv-concord\Scripts\python.exe`) in place of `python` below.
2. Install a compatible CPU build of PyTorch if missing. A tested configuration uses `python -m pip install torch==2.5.1`. On Linux and Windows use the PyTorch CPU index for that command if appropriate.
3. Use the requested version. Prefer a supplied 1.1.1 or 1.1.0 checkout or trusted local wheel when it matches. For the checkout, verify `src/concord/__init__.py` and run `python -m pip install .` from its root. For a supplied wheel use `python -m pip install <path-to-wheel>`. For PyPI, check which version is available and install the exact requested version, for example `python -m pip install concord-sc==1.1.1` or `python -m pip install concord-sc==1.1.0`. If the exact version is unavailable, request the checkout or wheel. Never substitute the unrelated `concord` distribution or silently fall back to 1.0.13, which lacks this demo.
4. Run `python -m pip check` and confirm the import from the run directory. Set the expected version in this check to match the requested installation.

```sh
python -c "import concord, torch, importlib.metadata as m; print(concord.__file__, concord.__version__, torch.__version__); assert m.version('concord-sc') == concord.__version__ in ('1.1.0', '1.1.1')"
```

## Python fit and check

Choose a fresh output path. If a previous result exists, use a different name. Run `python -m concord.demo --output concord-demo`. Add `--dataset pbmc3k` for the requested public dataset.

Read `summary.json` and verify the exit status and artifacts. On generated data, 512 reference cells and 64 projected query cells give a 576 × 100 embedding. A successful run checks the reloaded encoder on query columns in reverse order. PBMC3k fits all 2,638 labeled cells and checks the reloaded embedding on those same cells. The command checks numerical agreement with a tolerance.

Show `embedding.png` and report the version, matrix shape, maximum reload error and paths to `cells.h5ad`, `model/` and `summary.json`. Explain that the plot is a two-dimensional view of the 100 coordinates in `obsm["Concord"]`. On generated data, the groups were simulated. If a check fails, report the command and the relevant error before claiming success.

## PBMC3k integration in Python

For a Python integration walkthrough use the [two-run notebook](https://qinzhu.github.io/Concord_documentation/notebooks/pbmc_tutorial/pbmc_tutorial.ipynb). The CLI demo above is a single fit. The notebook fits the original sample without a domain and then simulates a technical shift and supplies `sim_batch` for ranking and sampling. Keep raw counts for the second run and use separate checkpoints. Review mixing within cell types and agreement with reference labels together. For real input use its experimental design and skip simulation.

## R and Seurat 5

Use `assets/seurat/` in the skill ZIP or `integrations/seurat/` in a source checkout. The [R ZIP](https://qinzhu.github.io/Concord_documentation/downloads/CONCORD-Seurat.zip) contains the same files. Work in a fresh copy. Check Seurat 5, Matrix and jsonlite and set `CONCORD_PYTHON` to the environment's absolute interpreter path.

- **PBMC3k tutorial.** Run `Rscript --vanilla example.R` or source the file in R. The first run may download two Scanpy datasets. Check the two 2,638 × 100 embeddings, original barcode order, metadata and 15 epochs. Show `original_plot` and `comparison`. In a headless session use `ggplot2::ggsave("comparison.png", comparison, width = 10.75, height = 9.7)` after sourcing the example. Report `scores`. The first fit uses one sample. The second uses an artificial count shift, with PCA as its unintegrated baseline. Cell-type labels serve only for display and evaluation. This simulation cannot establish performance on real technical batches.
- **Offline check.** Run `smoke_test.R` for the Seurat `pbmc_small` example, 80 × 16. The `groups` field is illustrative. Only this example uses `pbmc_small_cell_types.csv`. For the direct Python comparison run `validate.R` in a fresh R session.

For a user's Seurat object, source `RunCONCORD.R`, use normalized RNA layers and variable features, and check the technical batch design. Omit `batch` for pooled training. Use an existing annotation column for `DimPlot`. The demo lookup table belongs only to `pbmc_small`. See [the Seurat tutorial](https://qinzhu.github.io/Concord_documentation/seurat/#your-data). This interface saves the reduction in R. Use Python for checkpoint projection.
