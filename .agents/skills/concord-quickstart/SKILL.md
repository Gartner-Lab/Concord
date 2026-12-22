---
name: concord-quickstart
description: Install Gartner Lab's concord-sc 1.1.x, run the synthetic, PBMC3k or Seurat 5 example, or choose CONCORD parameters for AnnData and Seurat workflows.
---

# Run CONCORD

Use the `concord-sc` distribution. Its Python import is `concord`. The default demo generates data locally. For an R request use the Seurat example below. Use `--dataset pbmc3k` for the public PBMC3k workflow, which may download two files. No demo needs private data.

For API names and settings, read [the API and parameter reference](references/api.md). For a user's own AnnData counts, use the separate [dataset skill](https://qinzhu.github.io/Concord_documentation/assistant/#dataset). If the user asks for a plan, give the plan without starting a fit.

## Set up

1. Use an isolated environment. Python 3.12 is a tested choice. Keep the same interpreter for pip, verification and the demo. For example, create a new environment with `python3.12 -m venv .venv-concord` and use `.venv-concord/bin/python` (Windows `.venv-concord\Scripts\python.exe`) in place of `python` below.
2. Install a compatible CPU build of PyTorch if missing. A tested configuration uses `python -m pip install torch==2.5.1`. On Linux and Windows use the PyTorch CPU index for that command if appropriate.
3. Use the requested version. Prefer a supplied 1.1.1 or 1.1.0 checkout or trusted local wheel when it matches. For the checkout, verify `src/concord/__init__.py` and run `python -m pip install .` from its root. For a supplied wheel use `python -m pip install <path-to-wheel>`. For the published 1.1.0 release use `python -m pip install concord-sc==1.1.0`. When 1.1.1 is requested, verify its availability or use the corresponding local build. If the exact version is unavailable, request the checkout or wheel. Never substitute the unrelated `concord` distribution or silently fall back to 1.0.13, which lacks this demo.
4. Run `python -m pip check` and confirm the import from the run directory. Set the expected version in this check to match the requested installation.

```sh
python -c "import concord, torch, importlib.metadata as m; print(concord.__file__, concord.__version__, torch.__version__); assert m.version('concord-sc') == concord.__version__ in ('1.1.0', '1.1.1')"
```

## R and Seurat 5

Use the [R example ZIP](https://qinzhu.github.io/Concord_documentation/downloads/CONCORD-Seurat.zip) or the checkout's `integrations/seurat` directory. The R files are distributed separately from the Python wheel and skill. Use a fresh working directory containing the extracted files. Check for Seurat 5, Matrix and jsonlite in R. Set `CONCORD_PYTHON` to the absolute path to the environment's interpreter and run `Rscript --vanilla example.R` or source the file in R. The script launches Python separately.

Confirm 80 cells × 16 dimensions in the original barcode order, unchanged metadata and a UMAP from the `concord` reduction. Show the example plot. The two example groups illustrate the batch argument. The R preview stores coordinates, with no checkpoint or reload test. For a numerical comparison run `validate.R` in a fresh R process.

## Python fit and check

Choose a fresh output path. If a previous result exists, use a different name. Run `python -m concord.demo --output concord-demo`. Add `--dataset pbmc3k` for the requested public dataset.

Read `summary.json` and verify the exit status and artifacts. On generated data, 512 reference cells and 64 projected query cells give a 576 × 100 embedding. A successful run checks the reloaded encoder on query columns in reverse order. PBMC3k fits all 2,638 labeled cells and checks the reloaded embedding on those same cells. The command checks numerical agreement with a tolerance.

Show `embedding.png` and report the version, matrix shape, maximum reload error and paths to `cells.h5ad`, `model/` and `summary.json`. Explain that the plot is a two-dimensional view of the 100 coordinates in `obsm["Concord"]`. On generated data, the groups were simulated. If a check fails, report the command and the relevant error before claiming success.
