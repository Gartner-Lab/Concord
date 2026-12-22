#!/usr/bin/env python
"""Fit a local CONCORD 1.1.x embedding from AnnData counts or a prepared matrix.

python scripts/run_concord.py --input cells.h5ad --output trial --batch-key library
python scripts/run_concord.py --input cells.h5ad --output prep --batch-key library --prepare-only
python scripts/run_concord.py --prepared prep/input.h5ad --output trial2 --batch-key library

Each command needs a new directory. Preparation and fitting both use RAM.
"""
import argparse
import contextlib
import json
import logging
import os
from pathlib import Path
import platform
import re
import shlex
import sys
import time
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from dataset_io import (check_values, count_matrix, device_for, gene_digest, new_folder,
                        normalize, read_counts, stop, validate_ids)


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def metadata(data, keys):
    for key in keys:
        if key not in data.obs:
            stop(f"Missing obs column {key!r}. Include it during preparation too.")
        values = data.obs[key]
        if values.isna().any() or values.astype(str).str.strip().eq("").any():
            stop(f"Check missing or empty labels in {key!r} before using it.")


def prepare(args, ccd):
    data = read_counts(args.input, args.counts)
    log(f"Read {data.n_obs:,} cells × {data.n_vars:,} genes from {args.counts}")
    x, totals = count_matrix(data, args.allow_non_integer)
    keys = list(dict.fromkeys(k for k in [args.batch_key, args.feature_batch_key,
                                           *args.color_by, *args.check_key] if k))
    metadata(data, keys)
    keep = np.ones(data.n_vars, dtype=bool)
    if args.gene_mask_column:
        field = data.var.get(args.gene_mask_column)
        if field is None or not pd.api.types.is_bool_dtype(field) or field.isna().any():
            stop("--gene-mask-column must name a boolean var column without missing values.")
        keep &= field.to_numpy(dtype=bool)
    if args.exclude_genes_regex:
        keep &= ~data.var_names.str.contains(args.exclude_genes_regex, regex=True)
    n = int(keep.sum())
    if n < 2:
        stop("Too few eligible genes for variance ranking.")
    target = float(args.target_sum if args.target_sum is not None else np.median(totals))
    n_top = min(args.n_features, n) if args.n_features else min(3000, n // 2)
    slim = ad.AnnData(X=x[:, keep].astype(np.float32, copy=False),
                      obs=data.obs[keys].copy(), var=data.var.loc[keep, []].copy())
    options = dict(n_top_features=n_top, flavor="seurat_v3", batch_key=args.feature_batch_key,
                   batch_fallback=args.batch_fallback, min_cells=args.min_cells,
                   min_batch_size=args.min_batch_size, subsample_frac=args.subsample_frac,
                   random_state=args.feature_seed)
    log(f"Ranking {n_top:,} of {n:,} eligible genes on counts. Normalization uses all {data.n_vars:,}.")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        features = list(ccd.ul.select_features(slim, **options))
    del slim
    notices = [str(w.message) for w in caught if issubclass(w.category, (UserWarning, RuntimeWarning))]
    for message in notices:
        log(f"Feature selection warning: {message}")
    if not features:
        stop("No genes selected. Check detection thresholds and input scale.")
    values = normalize(x, totals, target, data.var_names.get_indexer(features))
    prepared = ad.AnnData(X=values, obs=data.obs[keys].copy(), var=data.var.loc[features, []].copy())
    # A JSON string preserves nulls and lists across AnnData versions.
    prepared.uns["concord_prepare"] = dict(
        normalize_target=target, target_is="median total counts" if args.target_sum is None else "given",
        eligible_genes=n, all_genes=data.n_vars, counts=args.counts, source=str(args.input),
        gene_set_sha256=gene_digest(data.var_names),
        selection=json.dumps(dict(options=options, warnings=notices, gene_mask=args.gene_mask_column,
            exclude_regex=args.exclude_genes_regex, allow_non_integer=args.allow_non_integer,
            pooled_retry=any("Retrying once with pooled cells" in message for message in notices))),
    )
    return prepared


def available_memory_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except (ImportError, OSError, RuntimeError):
        return None


def neighbour_checks(latent, obs, batch_keys, label_keys, seed, k=30, sample=20000):
    """Exclude self. For conditional mixing, restrict both the graph and null to each label."""
    from sklearn.neighbors import NearestNeighbors

    keys = list(dict.fromkeys([*batch_keys, *label_keys]))
    if not keys:
        return dict(cells_sampled=0, k=0, by_column={})
    # Fix the subset independently of the model seed when comparing fits.
    rows = np.sort(np.random.default_rng(seed).choice(len(latent), min(sample, len(latent)), replace=False))
    k = min(k, len(rows) - 1)
    idx = NearestNeighbors(n_neighbors=k, metric="cosine").fit(latent[rows]).kneighbors(return_distance=False)
    columns = {}
    for key in keys:
        col = obs[key].iloc[rows]
        if key in batch_keys or not (pd.api.types.is_numeric_dtype(col) and col.nunique() > 20):
            columns[key] = col.astype(str).to_numpy()

    out = {}
    for key, values in columns.items():
        same = values[idx] == values[:, None]
        _, counts = np.unique(values, return_counts=True)
        chance = float((counts * (counts - 1)).sum() / (len(rows) * (len(rows) - 1)))
        out[key] = dict(same_value_among_neighbours=float(same.mean()), expected_if_mixed=chance,
                        levels=len(counts))
        if key not in batch_keys:
            continue
        for label in label_keys:
            if label == key or label not in columns:
                continue
            groups = columns[label]
            within = groups[idx] == groups[:, None]
            degree = within.sum(axis=1)
            matches = (same & within).sum(axis=1)
            frame = pd.DataFrame({"label": groups, "batch": values})
            size = frame.groupby("label").batch.transform("size").to_numpy()
            pair = frame.groupby(["label", "batch"]).batch.transform("size").to_numpy()
            expected = (pair - 1) / np.maximum(1, size - 1)

            def summary(ix):
                valid = ix[degree[ix] > 0]
                return dict(cells=len(ix), cells_with_neighbors=len(valid),
                            same=float((matches[valid] / degree[valid]).mean()) if len(valid) else None,
                            expected_if_mixed=float(expected[valid].mean()) if len(valid) else None)

            by_label = frame.groupby("label").indices
            out[key][f"within_{label}"] = dict(
                **summary(np.arange(len(rows))),
                by_level={val: summary(ix) for val, ix in by_label.items()} if len(by_label) <= 60 else None,
            )
    return dict(cells_sampled=len(rows), sample_seed=seed, k=k, by_column=out)


def plot_panels(coords, obs, keys, path, title):
    """One scatter a column. Categorical columns with many levels get no legend."""
    from matplotlib.figure import Figure

    palette = ["#305ad9", "#ea6474", "#008871", "#9154cb", "#c87700", "#238aac", "#955c3c", "#676780",
               "#7aa6ff", "#f2a3ab", "#5cc5ad", "#c3a1e6", "#e8b05c", "#7fc4dc", "#c79c80", "#a9a9b8"]
    keys = keys or [None]
    fig = Figure(figsize=(6.4 * len(keys), 5.2), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(keys)))
    order = np.random.default_rng(0).permutation(len(coords))      # no value is drawn on top of the others
    size = float(np.clip(40000 / len(coords), 0.3, 14))
    for ax, key in zip(axes, keys):
        if key is None:
            ax.scatter(*coords[order].T, s=size, linewidths=0, color="#676780", rasterized=True)
        elif obs[key].dtype.kind in "fiu" and obs[key].nunique() > 20:
            values = obs[key].to_numpy()[order]
            points = ax.scatter(*coords[order].T, s=size, linewidths=0, c=values, cmap="viridis", rasterized=True)
            fig.colorbar(points, ax=ax, shrink=0.7, label=key)
        else:
            values = obs[key].astype(str).to_numpy()
            levels = sorted(set(values))
            code = {level: i for i, level in enumerate(levels)}
            colours = np.array([palette[code[v] % len(palette)] for v in values])
            ax.scatter(*coords[order].T, s=size, linewidths=0, c=colours[order], rasterized=True)
            if len(levels) <= len(palette):
                handles = [ax.scatter([], [], s=24, color=palette[i], label=level) for level, i in code.items()]
                ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8)
            else:
                ax.text(0.01, 0.01, f"{len(levels)} levels, colours repeat", transform=ax.transAxes, fontsize=8, color="#676780")
        ax.set_title(f"{title}   /   {key or 'cells'}", loc="left", fontsize=10)
        ax.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="AnnData file with raw counts")
    source.add_argument("--prepared", help="input.h5ad from --prepare-only or --keep-input")
    p.add_argument("--output", required=True, help="new directory for this run")
    prep = p.add_argument_group("raw count preparation")
    prep.add_argument("--counts", default="X", help="X, raw for raw.X, or a layer name")
    prep.add_argument("--n-features", type=int, help="default 3000 or half of eligible genes below 6000")
    prep.add_argument("--feature-batch-key", help="obs column for gene ranking only")
    prep.add_argument("--batch-fallback", choices=["pooled", "raise"], default="pooled")
    prep.add_argument("--min-cells", type=int, default=10, help="gene detection threshold")
    prep.add_argument("--min-batch-size", type=int, default=0, help="exclude small groups from ranking only")
    prep.add_argument("--subsample-frac", type=float, default=1.0, help="subsample for gene ranking only")
    prep.add_argument("--feature-seed", type=int, default=0, help="independent seed for gene ranking")
    prep.add_argument("--gene-mask-column", help="boolean var column identifying eligible genes")
    prep.add_argument("--exclude-genes-regex", help="exclude matching names from ranking only")
    prep.add_argument("--target-sum", type=float, help="normalization target, default median library size")
    prep.add_argument("--allow-non-integer", action="store_true", help="accept confirmed fractional counts")
    prep.add_argument("--prepare-only", action="store_true", help="write input.h5ad and stop")
    p.add_argument("--keep-input", action="store_true", help="save prepared matrix with a full fit")
    p.add_argument("--batch-key", help="technical batch obs column for training")
    p.add_argument("--p-intra-domain", type=float, default=1.0, help="target fraction of cells from the anchor domain")
    p.add_argument("--latent-dim", type=int, default=100)
    p.add_argument("--epochs", type=int, default=15, help="training epochs, default 15 at every dataset size")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--preload-dense", choices=["auto", "yes", "no"], default="auto")
    p.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 1))
    p.add_argument("--color-by", nargs="+", default=[], help="obs columns for plots and label checks")
    p.add_argument("--check-key", nargs="+", default=[], help="check mixing without plotting or training on these columns")
    p.add_argument("--no-umap", action="store_true")
    p.add_argument("--concord-option", action="append", default=[], metavar="NAME=JSON",
                   help="additional training option, e.g. clr_temperature=0.4 or compact_masks=true")
    args = p.parse_args()
    if args.prepared:
        for option in prep._group_actions:
            if getattr(args, option.dest) != option.default:
                p.error(f"{option.option_strings[0]} requires --input. Prepared data already includes preprocessing.")
    if args.min_batch_size and not args.feature_batch_key:
        p.error("--min-batch-size applies to --feature-batch-key only")
    if min(args.threads, args.epochs, args.latent_dim) < 1 or args.batch_size < 4:
        p.error("Require positive threads, epochs and dimensions, and batch size >= 4.")
    if args.n_features is not None and args.n_features < 1:
        p.error("--n-features must be positive")
    if not 0 <= args.p_intra_domain <= 1 or (args.p_intra_domain != 1 and not args.batch_key):
        p.error("--p-intra-domain must be in [0, 1] and requires a batch column when changed")
    return args


def extra_options(items):
    allowed = {"clr_beta", "clr_temperature", "element_mask_prob", "feature_mask_prob",
               "encoder_dims", "dropout_prob", "lr", "schedule_ratio", "compact_masks",
               "chunked", "chunk_size", "train_frac", "knn_warmup_epochs", "p_intra_knn",
               "sampler_knn", "use_faiss", "use_ivf", "dist_metric", "norm_type"}
    options = {}
    for item in items:
        key, _, value = item.partition("=")
        if key not in allowed or key in options:
            stop(f"Unsupported or repeated option {key!r}. Available training options: {sorted(allowed)}")
        try:
            options[key] = json.loads(value)
            json.dumps(options[key], allow_nan=False)
        except ValueError:
            stop(f"Use NAME=JSON for {item!r}.")
    return options


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def fit(args):
    import torch
    import concord as ccd
    if ccd.__version__ not in {"1.1.0", "1.1.1"}:
        stop(f"Use concord-sc 1.1.0 or 1.1.1 for this workflow. Found {ccd.__version__}.")
    extra = extra_options(args.concord_option)
    start = time.monotonic()
    out = new_folder(args.output)
    torch.set_num_threads(args.threads)
    log(f"CONCORD {ccd.__version__}, torch {torch.__version__}, {args.threads} CPU threads")
    if args.prepared:
        data = ad.read_h5ad(args.prepared)
        if "concord_prepare" not in data.uns or "selection" not in data.uns["concord_prepare"]:
            stop("Expected input.h5ad from the current skill's --prepare-only or --keep-input.")
        validate_ids(data)
        check_values(data.X, allow_fractional=True)
    else:
        data = prepare(args, ccd)
    if data.n_obs < 4:
        stop("Need at least four cells for training.")
    keys = list(dict.fromkeys(k for k in [args.batch_key, *args.color_by, *args.check_key] if k))
    metadata(data, keys)
    genes = list(data.var_names)
    prep = {k: v.item() if isinstance(v, np.generic) else v for k, v in data.uns["concord_prepare"].items()}
    prep["selection"] = json.loads(prep["selection"])
    (out / "features.txt").write_text("\n".join(genes) + "\n", encoding="utf-8")
    if args.prepare_only or args.keep_input:
        data.write_h5ad(out / "input.h5ad")
    if args.prepare_only:
        write_json(out / "prepare.json", prep)
        log(f"Wrote {out / 'input.h5ad'} with {data.n_obs} cells and {len(genes)} genes.")
        return
    original = data.obs_names.copy()
    annotations = data.obs[keys].copy()
    notices = list(prep["selection"]["warnings"])
    domain = args.batch_key
    domains = None
    if domain:
        data.obs[domain] = data.obs[domain].astype(str).astype("category")
        sizes = data.obs[domain].value_counts()
        domains = dict(levels=len(sizes), smallest=int(sizes.min()), largest=int(sizes.max()),
                       under_4_cells=int((sizes < 4).sum()))
        if len(sizes) == 1:
            if args.p_intra_domain != 1:
                stop("Cross-domain sampling needs multiple domains.")
            notices.append(f"{domain} has one level. Using pooled training.")
            domain = None
        elif domains["under_4_cells"] and args.p_intra_domain == 1:
            if sizes.max() < 4:
                stop("Every domain has fewer than four cells. Revisit the grouping.")
            notices.append("Groups under four cells form no default training minibatch. Their cells are still embedded.")
        for key in args.color_by:
            if key != args.batch_key and data.obs.groupby(args.batch_key, observed=True)[key].nunique().max() <= 1:
                notices.append(f"Each {args.batch_key} has only one {key}. Check possible confounding with biology.")
    device, gpu = device_for(args.device)
    dense_gb = data.n_obs * data.n_vars * 4 / 1e9
    free = available_memory_gb()
    preload = args.preload_dense == "yes"
    if args.preload_dense == "auto":
        preload = bool(device == "cpu" and free and dense_gb < 0.4 * free
                       and not extra.get("compact_masks") and not extra.get("chunked"))
    config = dict(seed=args.seed, normalize_total=False, log1p=False, domain_key=domain, num_workers=0,
                  latent_dim=args.latent_dim, n_epochs=args.epochs, batch_size=args.batch_size,
                  p_intra_domain=args.p_intra_domain, preload_dense=preload, device=device,
                  legacy_verbose_sampling=False, **extra)
    log(f"Fitting {args.epochs} epochs on {device}, dense input {dense_gb:.3f} GB, preload={preload}.")
    logger = logging.getLogger("concord")
    with open(out / "fit.log", "w", encoding="utf-8") as progress, \
            contextlib.redirect_stdout(progress), contextlib.redirect_stderr(progress):
        logger.handlers[:] = [logging.StreamHandler(progress)]
        model = ccd.Concord(data, input_feature=genes, save_dir=str(out / "model"), verbose=False, **config)
        fit_start = time.monotonic()
        model.fit_transform(output_key="X_concord", save_model=True)
        fit_seconds = time.monotonic() - fit_start
    latent = np.asarray(data.obsm["X_concord"], dtype=np.float32)
    fields = ("epoch", "train_loss", "train_batches", "train_rows", "lr", "next_lr", "val_loss")
    history = [{k: h.get(k) for k in fields} for h in model.history]
    steps = sum(h["train_batches"] for h in history)
    report = dict(status="failed", cells=data.n_obs, features=len(genes), embedding_shape=list(latent.shape),
                  prepare=prep, domain=domain, domains=domains, config=config, epochs=len(history),
                  optimizer_steps=steps, checkpoint_id=model.checkpoint_id, history=history, warnings=notices,
                  environment=dict(concord=ccd.__version__, torch=str(torch.__version__), python=sys.version.split()[0],
                                   platform=platform.platform(), device=device, gpu=gpu, threads=args.threads),
                  command=shlex.join(sys.argv), seconds=dict(fit=round(fit_seconds, 3)))
    problems = []
    if not data.obs_names.equals(original) or latent.shape != (data.n_obs, args.latent_dim):
        problems.append("Unexpected output dimensions or cell order.")
    if not np.isfinite(latent).all() or np.all(np.ptp(latent, axis=0) < 1e-8):
        problems.append("Non-finite or constant embedding.")
    losses = [h["train_loss"] for h in history]
    if not steps or not losses or not all(v is not None and np.isfinite(v) for v in losses):
        problems.append("Missing updates or non-finite training loss.")
        for h in history:
            if h["train_loss"] is not None and not np.isfinite(h["train_loss"]):
                h["train_loss"] = None
    elif len(losses) >= 2 and np.ptp(losses) < 1e-7:
        problems.append("Loss never moved. Inspect the data, augmentation and batch composition before reuse.")
    elif len(losses) >= 2 and losses[-1] >= losses[0] - 1e-6:
        notices.append("Loss did not decrease overall. Check training, input scale and the sampling design.")
    report["problems"] = problems
    if problems:
        write_json(out / "run.json", report)
        stop(" ".join(problems))
    np.savez_compressed(out / "latent.npz", X_concord=latent, obs_names=original.to_numpy().astype(str))
    result = ad.AnnData(obs=annotations, obsm={"X_concord": latent}, shape=(len(original), 0))
    result.write_h5ad(out / "embedding.h5ad")
    write_json(out / "run.json", report)
    check_keys = list(dict.fromkeys(([domain] if domain else []) + args.check_key))
    checks = neighbour_checks(latent, annotations, check_keys, args.color_by, seed=0)
    report["neighbour_checks"] = checks
    for key, values in checks["by_column"].items():
        log(f"{key}: same-neighbor share {values['same_value_among_neighbours']:.3f}, random reference {values['expected_if_mixed']:.3f}")
    if not args.no_umap:
        t = time.monotonic()
        ccd.ul.run_umap(result, source_key="X_concord", result_key="X_concord_UMAP", n_components=2,
                        n_neighbors=min(30, data.n_obs - 1), min_dist=0.1, metric="cosine", random_state=args.seed)
        coords = np.asarray(result.obsm["X_concord_UMAP"], dtype=np.float32)
        if not np.isfinite(coords).all():
            stop("UMAP returned non-finite coordinates. Inspect the saved latent matrix.")
        pd.DataFrame(coords, index=original, columns=["UMAP1", "UMAP2"]).to_csv(out / "umap.csv")
        (out / "plots").mkdir()
        plots = {}
        for i, key in enumerate(list(dict.fromkeys(([domain] if domain else []) + args.color_by)) or [None]):
            safe = re.sub(r"[^a-zA-Z0-9_-]", "_", key or "cells")[:70]
            name = f"umap_{i:02d}_{safe}.png"
            plot_panels(coords, result.obs, [key], out / "plots" / name, "CONCORD")
            plots[name] = key
        report["plots"] = plots
        report["seconds"]["umap_and_plots"] = round(time.monotonic() - t, 3)
        result.write_h5ad(out / "embedding.h5ad")
    report["seconds"]["all"] = round(time.monotonic() - start, 3)
    report["status"] = "ok"
    write_json(out / "run.json", report)
    for message in notices:
        log(f"Review: {message}")
    log(f"Saved {latent.shape}, {steps} optimizer steps, loss {losses[0]:.4f} to {losses[-1]:.4f}, in {out}")


if __name__ == "__main__":
    fit(parse_args())
