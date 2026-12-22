#!/usr/bin/env python
"""Look at an AnnData file before fitting CONCORD and report what the fit needs to know.

Reads annotations and samples matrix storage without loading full expression layers. Prints a short report and,
with --json, writes the same facts to a file.

    python inspect_input.py cells.h5ad [--json report.json] [--n-features 3000]

It answers four questions:
  1. Which matrices contain sampled values consistent with counts?
  2. Which obs columns could be the technical batch, and how many cells does each level hold?
  3. Does a candidate batch hold a single cell state (which would stop CONCORD contrasting states)?
  4. How much memory would a dense preload of the selected features take?
"""
import argparse
import json
import re
import h5py
from anndata.io import read_elem

import numpy as np

BATCH_HINTS = r"batch|sample|library|lib_|donor|patient|individual|run|lane|chip|plate|experiment|orig\.ident|dataset|study|channel|replicate|pool"
LABEL_HINTS = r"cell_?type|celltype|annot|cluster|leiden|louvain|lineage|state|label|class|identity|population|tissue|organ|region|genotype|condition|treatment|perturb|phenotype|sort"
TIME_HINTS = r"stage|time|day|age|week|hour|hpf|dpf"


def sample_values(node, limit=65536):
    """Read a bounded number of entries from dense, CSR and CSC HDF5 arrays."""
    if isinstance(node, h5py.Group):
        if "data" not in node:
            raise ValueError("Expected CSR or CSC storage")
        values = node["data"]
        if not len(values):
            return np.empty(0)
        span = min(len(values), limit // 32)
        starts = np.unique(np.linspace(0, len(values) - span, 32).astype(int))
        return np.concatenate([values[start:start + span] for start in starts])
    n, m = node.shape
    if not n or not m:
        return np.empty(0)
    width = min(m, limit)
    rows = np.unique(np.linspace(0, n - 1, min(n, 200, limit // width)).astype(int))
    return node[rows, :width]


def describe_values(block):
    """Whether a block of the matrix looks like raw counts."""
    data = np.asarray(block).ravel()
    data = np.asarray(data, dtype=np.float64)
    data = data[data != 0]
    if data.size == 0:
        return dict(kind="empty", note="the sampled rows hold no nonzero values")
    if not np.isfinite(data).all():
        return dict(kind="non-finite values")
    whole = bool(np.all(np.abs(data - np.round(data)) < 1e-6))
    out = dict(
        whole_numbers=whole,
        negative_values=bool((data < 0).any()),
        max=float(data.max()),
        min_nonzero=float(data.min()),
        share_of_ones=round(float(np.mean(data == 1)), 3),
    )
    if whole and not out["negative_values"]:
        out["kind"] = "count-like"
    elif out["negative_values"]:
        out["kind"] = "scaled or corrected values (negative entries)"
    elif out["max"] < 30:
        out["kind"] = "log-transformed or normalised values"
    else:
        out["kind"] = "normalised values (not whole numbers)"
    return out


def is_continuous(col):
    return col.dtype.kind in "fiu" and col.nunique(dropna=True) > 50


def column_summary(obs, name):
    col = obs[name]
    if is_continuous(col):
        return dict(continuous=True, missing=int(col.isna().sum()), min=float(col.min()), max=float(col.max()))
    levels = col.dropna().astype(str).value_counts()
    return dict(
        levels=int(levels.size),
        missing=int(col.isna().sum()),
        smallest=int(levels.min()) if len(levels) else 0,
        largest=int(levels.max()) if len(levels) else 0,
        under_4_cells=int((levels < 4).sum()),
        top={str(k): int(v) for k, v in levels.head(6).items()},
    )


def states_per_batch(obs, batch, label):
    """How many levels of another column each batch level holds: a batch with one state cannot contrast states."""
    table = obs.groupby(batch, observed=True)[label].nunique()
    return dict(
        label=label,
        batches=int(table.size),
        batches_with_one_state=int((table <= 1).sum()),
        median_states_per_batch=float(table.median()),
        states_total=int(obs[label].nunique()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="AnnData file (.h5ad)")
    parser.add_argument("--json", help="also write the report to this file")
    parser.add_argument("--n-features", type=int, default=3000, help="number of genes planned for the fit (memory estimate)")
    parser.add_argument("--label-key", nargs="+", default=[], help="obs columns indicating cell state")
    parser.add_argument("--batch-key", nargs="+", default=[], help="also inspect these candidate technical batches")
    args = parser.parse_args()

    if args.n_features < 1:
        parser.error("--n-features must be positive")
    with h5py.File(args.input, "r") as handle:
        obs = read_elem(handle["obs"])
        var = read_elem(handle["var"])
        if not len(obs):
            parser.error("no cells")
        report = dict(file=args.input, cells=len(obs), genes=len(var), matrices={},
                      gene_names_unique=var.index.is_unique, cell_names_unique=obs.index.is_unique,
                      gene_name_examples=list(map(str, var.index[:5])), few_genes=len(var) < 6000)
        places = {"X": handle["X"]} if "X" in handle else {}
        for name, matrix in handle.get("layers", {}).items():
            places[f"layers['{name}']"] = matrix
        if "raw/X" in handle:
            raw = read_elem(handle["raw/var"])
            report.update(raw_genes=len(raw), raw_gene_names_unique=raw.index.is_unique)
            places["raw.X"] = handle["raw/X"]
        for name, matrix in places.items():
            try:
                info = describe_values(sample_values(matrix))
                info["storage"] = str(matrix.attrs.get("encoding-type", "array"))
            except (ValueError, TypeError, OSError) as error:
                info = dict(kind="could not be read", note=str(error)[:200])
            report["matrices"][name] = info
    counts_at = [key for key, info in report["matrices"].items() if info["kind"] == "count-like"]
    report["counts_candidates"] = counts_at
    report["sampling_note"] = "Sampled values cannot establish raw-count provenance. Verify preprocessing."
    # 2. candidate columns
    candidates = dict(batch=[], label=[], time=[])
    for name in obs.columns:
        n_levels = obs[name].nunique(dropna=True)
        numeric = is_continuous(obs[name]) and not re.search(BATCH_HINTS, name, re.I)
        if numeric or n_levels < 2 or n_levels > max(2, len(obs) // 20):
            if re.search(TIME_HINTS, name, re.I) and n_levels >= 2:
                candidates["time"].append(name)
            continue
        if re.search(BATCH_HINTS, name, re.I):
            candidates["batch"].append(name)
        if re.search(LABEL_HINTS, name, re.I):
            candidates["label"].append(name)
        if re.search(TIME_HINTS, name, re.I):
            candidates["time"].append(name)
    for role, names in (("batch", args.batch_key), ("label", args.label_key)):
        for name in names:
            if name not in obs.columns:
                parser.error(f"--{role}-key '{name}' is not an obs column. Columns: {list(obs.columns)}")
            if name not in candidates[role]:
                candidates[role].append(name)
    report["candidate_columns"] = candidates
    report["columns"] = {name: column_summary(obs, name) for kind in candidates.values() for name in kind}
    report["all_obs_columns"] = {name: int(obs[name].nunique(dropna=True)) for name in obs.columns}

    # 3. does a batch hold one state only: every candidate batch against every other column with few levels,
    #    whatever it is called (a column this script did not recognise as a label may still be the cell state)
    few = [name for name in obs.columns if not is_continuous(obs[name]) and 2 <= obs[name].nunique(dropna=True) <= 200]
    few = list(dict.fromkeys(few + args.label_key))
    report["states_per_batch"] = {}
    for batch in candidates["batch"]:
        for label in few:
            if label != batch and obs[batch].notna().any():
                report["states_per_batch"].setdefault(batch, []).append(states_per_batch(obs, batch, label))

    # 4. memory
    dense_gb = len(obs) * args.n_features * 4 / 1e9
    report["memory"] = dict(
        dense_preload_gb=round(dense_gb, 2),
        note=f"One dense float32 copy of {args.n_features} features. Excludes input, workspace and outputs.",
    )

    # the short report
    print(f"{args.input}: {report['cells']:,} cells x {report['genes']:,} genes")
    if not report["cell_names_unique"]:
        print("  ! duplicated barcodes. Resolve cell identifiers before fitting.")
    if report["few_genes"]:
        print(f"  ! only {report['genes']:,} genes: check for prior filtering. Totals for normalisation are then over these genes only;")
        print("    use the unfiltered counts if they exist; under 6,000 genes the fit reads half of them unless told otherwise")
    if not report["gene_names_unique"]:
        print("  ! gene names are not unique: make them unique before the fit (adata.var_names_make_unique())")
    for name, info in report["matrices"].items():
        extra = f", max {info['max']:g}" if "max" in info else ""
        print(f"  {name:<22} {info.get('kind', '?')}{extra}")
    if counts_at:
        print(f"  possible counts (verify provenance): {', '.join(counts_at)}")
    else:
        print("  ! no matrix looks like raw counts: seurat_v3 gene selection needs them (see SKILL.md, 'No raw counts')")
    other = [name for name in few if not any(name in names for names in candidates.values())]
    if other:
        print("  other columns with few levels: " + ", ".join(f"{name} ({report['all_obs_columns'][name]})" for name in other))
    for kind in ("batch", "label", "time"):
        for name in candidates[kind]:
            s = report["columns"][name]
            if s.get("continuous"):
                print(f"  {kind:<6} candidate  {name:<24} continuous, {s['min']:g} to {s['max']:g}")
                continue
            small = f", {s['under_4_cells']} levels under 4 cells" if s["under_4_cells"] else ""
            missing = f", {s['missing']} missing" if s["missing"] else ""
            print(f"  {kind:<6} candidate  {name:<24} {s['levels']} levels, {s['smallest']:,} to {s['largest']:,} cells{small}{missing}")
    for batch, rows in report["states_per_batch"].items():
        single = [row for row in rows if row["batches_with_one_state"] == row["batches"]]
        partly = [row for row in rows if 0 < row["batches_with_one_state"] < row["batches"]]
        if single:
            names = ", ".join(f"'{row['label']}' ({row['states_total']} levels)" for row in single)
            print(f"  ! every level of '{batch}' holds a single level of: {names}")
            print(f"    If one of these is a cell state (population, tissue, cell type), check whether '{batch}' is confounded.")
            print("    Consider a coarser technical grouping with shared states. See references/choosing-the-batch.md")
        for row in partly:
            print(f"  ! {row['batches_with_one_state']} of {row['batches']} levels of '{batch}' hold a single level of '{row['label']}'")
    print(f"  dense preload of {args.n_features} features: {dense_gb:.2f} GB")

    if args.json:
        with open(args.json, "x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
