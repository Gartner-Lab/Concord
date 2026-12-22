"""Shared count validation and preprocessing for the CONCORD dataset skill."""
import hashlib
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp
from anndata.io import read_elem


def stop(message):
    raise SystemExit(f"STOPPED: {message}")


def new_folder(destination):
    out = Path(destination)
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        stop(f"{out} already exists. Choose a new output directory.")
    return out


def read_counts(path, counts):
    """Read only the chosen matrix and its matching annotations."""
    matrix = {"X": "X", "raw": "raw/X"}.get(counts, f"layers/{counts}")
    with h5py.File(path, "r") as handle:
        if "/" in counts or matrix not in handle:
            stop(f"No {matrix} in {path}. Inspect the file before choosing --counts.")
        data = ad.AnnData(
            X=read_elem(handle[matrix]), obs=read_elem(handle["obs"]),
            var=read_elem(handle["raw/var" if counts == "raw" else "var"]),
        )
    validate_ids(data)
    return data


def validate_ids(data):
    for name, index in [("cell", data.obs_names), ("gene", data.var_names)]:
        if (not len(index) or not index.is_unique or index.hasnans
                or index.str.contains(r"[\r\n]|^\s*$").any()):
            stop(f"Expected unique, nonempty, single-line {name} IDs. Resolve ambiguous identifiers first.")


def check_values(x, allow_fractional=False):
    """Check all stored values in bounded blocks, including rare invalid entries."""
    data = x.data if sp.issparse(x) else np.asarray(x).ravel()
    if data.dtype.kind not in "iuf":
        stop("Expected a numeric expression matrix.")
    for start in range(0, data.size, 1_000_000):
        v = data[start:start + 1_000_000]
        if not np.isfinite(v).all() or np.any(v < 0):
            stop("Expression contains negative or non-finite values.")
        if not allow_fractional and v.dtype.kind == "f" and np.any(abs(v - np.rint(v)) >= 1e-6):
            stop("Expected whole counts. Check --counts. For transformed data use the log-normalized workflow.")


def count_matrix(data, allow_fractional):
    check_values(data.X, allow_fractional)
    x = sp.csr_matrix(data.X)
    totals = np.asarray(x.sum(axis=1, dtype=np.float64)).ravel()
    if not np.isfinite(totals).all() or (totals <= 0).any():
        stop("Every cell must have a positive finite total count.")
    return x, totals


def normalize(x, totals, target, positions):
    """Use all genes for library size, then transform selected columns in model order."""
    if not np.isfinite(target) or target <= 0:
        stop("The normalization target must be finite and positive.")
    if (positions < 0).any():
        stop("Some fitted genes are absent. Check gene IDs and annotation before projection.")
    selected = x[:, positions].astype(np.float32, copy=False)
    values = (sp.diags((target / totals).astype(np.float32)) @ selected).tocsr()
    values.data = np.log1p(values.data)
    check_values(values, True)
    return values


def device_for(request):
    """Check a real kernel instead of inferring compatibility from architecture names."""
    import torch
    if request == "cpu":
        return "cpu", None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot see a CUDA device")
        probe = torch.ones((4, 4), device="cuda")
        if (probe @ probe).sum().item() != 64:
            raise RuntimeError("CUDA smoke test gave an unexpected value")
        return "cuda", torch.cuda.get_device_name(0)
    except (RuntimeError, AssertionError) as exc:
        if request == "cuda":
            stop(f"CUDA check failed. {exc}")
        print(f"Using CPU. {exc}", flush=True)
        return "cpu", None


def gene_digest(names):
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
