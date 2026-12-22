---
name: concord-quickstart
description: Install Gartner Lab's concord-sc and run a verified single-cell embedding example. Use for CONCORD 1.1.0 setup, a synthetic CPU smoke test, or an explicitly requested public PBMC3k demo.
---

# Run CONCORD

Use the `concord-sc` distribution. Its Python import is `concord`. The ordinary demo generates data locally. Only use `--dataset pbmc3k` if requested, as Scanpy may need to download two public files. Neither workflow needs user data or an external analysis service.

## Set up

1. Use an isolated environment. Python 3.12 is a tested choice. Keep the same interpreter for pip, verification and the demo. For example, create a new environment with `python3.12 -m venv .venv-concord` and use `.venv-concord/bin/python` (Windows `.venv-concord\Scripts\python.exe`) in place of `python` below.
2. Install a compatible CPU build of PyTorch if missing. A tested configuration uses `python -m pip install torch==2.5.1`. On Linux and Windows use the PyTorch CPU index for that command if appropriate.
3. Prefer a supplied 1.1.0 CONCORD checkout or trusted local wheel. For the checkout, verify `src/concord/__init__.py` and run `python -m pip install .` from its root. For a supplied wheel use `python -m pip install <path-to-wheel>`. Otherwise try `python -m pip install concord-sc==1.1.0`. If the exact version is unavailable, request the checkout or wheel. Never substitute the unrelated `concord` distribution or silently fall back to 1.0.13, which lacks this demo.
4. Run `python -m pip check` and confirm the import from the directory in which you will run the demo.

```sh
python -c "import concord, torch, importlib.metadata as m; print(concord.__file__, concord.__version__, torch.__version__); assert m.version('concord-sc') == concord.__version__ == '1.1.0'"
```

## Fit and check

Choose a fresh output path. If a previous result exists, use a different name. Run `python -m concord.demo --output concord-demo`. Add `--dataset pbmc3k` for the requested public dataset.

Read `summary.json` and verify the exit status and artifacts. On generated data, 512 reference cells and 64 projected query cells give a 576 × 100 embedding. A successful run checks the reloaded encoder on query columns in reverse order. PBMC3k fits all 2,638 labeled cells and checks the reloaded embedding on those same cells. The command checks numerical agreement with a tolerance.

Show `embedding.png` and report the version, matrix shape, maximum reload error and paths to `cells.h5ad`, `model/` and `summary.json`. Explain that the plot is a two-dimensional view of the 100 coordinates in `obsm["Concord"]`. On generated data, the groups were simulated. If a check fails, report the command and the relevant error before claiming success.
