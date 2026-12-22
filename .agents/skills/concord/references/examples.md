# Install CONCORD and run examples

## Set up

1. Use an isolated environment. Python 3.12 is a tested choice. Keep the same interpreter for pip, verification and the demo. For example, create a new environment with `python3.12 -m venv .venv-concord` and use `.venv-concord/bin/python` (Windows `.venv-concord\Scripts\python.exe`) in place of `python` below.
2. Install a compatible CPU build of PyTorch if missing. A tested configuration uses `python -m pip install torch==2.5.1`. On Linux and Windows use the PyTorch CPU index for that command if appropriate.
3. Use the requested version. Prefer a supplied 1.1.1 or 1.1.0 checkout or trusted local wheel when it matches. For the checkout, verify `src/concord/__init__.py` and run `python -m pip install .` from its root. For a supplied wheel use `python -m pip install <path-to-wheel>`. For the published 1.1.0 release use `python -m pip install concord-sc==1.1.0`. When 1.1.1 is requested, verify its availability or use the corresponding local build. If the exact version is unavailable, request the checkout or wheel. Never substitute the unrelated `concord` distribution or silently fall back to 1.0.13, which lacks this demo.
4. Run `python -m pip check` and confirm the import from the run directory. Set the expected version in this check to match the requested installation.

```sh
python -c "import concord, torch, importlib.metadata as m; print(concord.__file__, concord.__version__, torch.__version__); assert m.version('concord-sc') == concord.__version__ in ('1.1.0', '1.1.1')"
```

## Python fit and check

Choose a fresh output path. If a previous result exists, use a different name. Run `python -m concord.demo --output concord-demo`. Add `--dataset pbmc3k` for the requested public dataset.

Read `summary.json` and verify the exit status and artifacts. On generated data, 512 reference cells and 64 projected query cells give a 576 × 100 embedding. A successful run checks the reloaded encoder on query columns in reverse order. PBMC3k fits all 2,638 labeled cells and checks the reloaded embedding on those same cells. The command checks numerical agreement with a tolerance.

Show `embedding.png` and report the version, matrix shape, maximum reload error and paths to `cells.h5ad`, `model/` and `summary.json`. Explain that the plot is a two-dimensional view of the 100 coordinates in `obsm["Concord"]`. On generated data, the groups were simulated. If a check fails, report the command and the relevant error before claiming success.

## R and Seurat 5

For a demo use the skill's `assets/seurat/` folder. In a source checkout use `integrations/seurat/` at the repository root. The [R example ZIP](https://qinzhu.github.io/Concord_documentation/downloads/CONCORD-Seurat.zip) contains the same files. Work in a fresh copy of that folder, including `pbmc_small_cell_types.csv`. Check for Seurat 5, Matrix and jsonlite. Set `CONCORD_PYTHON` to the environment's absolute interpreter path and run `Rscript --vanilla example.R` or source the script from R. The script launches Python separately.

Check the 80 × 16 embedding, original barcode order and unchanged metadata in `pbmc`. Show both plots. In a headless R session, use `ggplot2::ggsave("umaps.png", patchwork::wrap_plots(pbmc_plot, cell_type_plot, ncol = 2), width = 10.5, height = 5)` after sourcing the example. The `groups` field stands in for technical batches in this one sample. The eight Scanpy PBMC3k annotations are matched by barcode on a plotting copy after fitting. Both panels must use the same coordinates. Run `validate.R` in a fresh R process for the numerical comparison if requested.

For a user's Seurat object, source `RunCONCORD.R`, use normalized RNA layers and variable features, and check the technical batch design. Omit `batch` for pooled training. Use an existing annotation column for `DimPlot`. The demo lookup table belongs only to `pbmc_small`. See [the Seurat tutorial](https://qinzhu.github.io/Concord_documentation/seurat/#your-data). This interface saves the reduction in R. Use Python for checkpoint projection.
