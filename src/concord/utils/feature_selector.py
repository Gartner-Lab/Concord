import anndata as ad
import numpy as np
from typing import List, Optional, Union
from pathlib import Path
import scanpy as sc
import pandas as pd
import logging
import warnings as _warnings
from scipy.sparse import issparse as _issparse
import matplotlib.pyplot as plt
import time
from ..model.knn import Neighborhood


logger = logging.getLogger(__name__)


# from https://stackoverflow.com/questions/48999542/more-efficient-weighted-gini-coefficient-in-python
def gini_coefficient(x):
    """
    Computes the Gini coefficient for a given array of values.

    Args:
        x (array-like): Input array of values.

    Returns:
        float: Gini coefficient, a measure of inequality in the distribution.
    """
    sorted_x = np.sort(x)
    n = len(x)
    cumx = np.cumsum(sorted_x, dtype=float)
    # The above formula, with all weights equal to 1 simplifies to:
    return (n + 1 - 2 * np.sum(cumx) / cumx[-1]) / n


def iff_select(adata,
               grouping: Union[str, pd.Series, List[str]] = 'cluster',
               cluster_min_cell_num=100,
               min_cluster_expr_fraction=0.1,
               emb_key='X_pca',
               metric='euclidean',
               k=512,
               knn_samples=100,
               use_faiss=True,
               use_ivf=True,
               n_top_genes=None,
               gini_cut=None,
               gini_cut_qt=None,
               figsize=(10, 3),
               save_path=None):
    """
    Selects informative features using the Informative Feature Filtering (IFF) approach (Zhu et al. 2020, Blood).

    Args:
        adata (AnnData): AnnData object containing single-cell data.
        grouping (Union[str, pd.Series, List[str]], optional): Grouping strategy for feature selection. Can be:
            - A column name from `adata.obs` (e.g., 'cluster').
            - A list of cluster labels.
            - 'cluster' to compute clustering on the embedding.
            - 'knn' to use k-nearest neighbors.
            Defaults to 'cluster'.
        cluster_min_cell_num (int, optional): Minimum number of cells per cluster to be considered. Defaults to 100.
        min_cluster_expr_fraction (float, optional): Minimum fraction of cells expressing a gene in a cluster. Defaults to 0.1.
        emb_key (str, optional): Key in `adata.obsm` for the embedding used in clustering. Defaults to 'X_pca'.
        metric (str, optional): Distance metric for k-NN search. Defaults to 'euclidean'.
        k (int, optional): Number of neighbors for k-NN search if `grouping='knn'`. Defaults to 512.
        knn_samples (int, optional): Number of samples for k-NN computation. Defaults to 100.
        use_faiss (bool, optional): Whether to use FAISS for k-NN computation. Defaults to True.
        use_ivf (bool, optional): Whether to use Inverted File Index for FAISS. Defaults to True.
        n_top_genes (int, optional): Number of top genes to select. If None, determined by Gini coefficient filtering. Defaults to None.
        gini_cut (float, optional): Gini coefficient cutoff for feature selection. If None, `gini_cut_qt` is used. Defaults to None.
        gini_cut_qt (float, optional): Quantile threshold for selecting genes based on Gini coefficient. Defaults to None.
        figsize (tuple, optional): Size of the Gini coefficient histogram plot. Defaults to (10, 3).
        save_path (str, optional): Path to save the Gini coefficient histogram plot. Defaults to None.

    Returns:
        List[str]: List of selected informative feature names.
    """

    # Check if grouping is a column in adata.obs
    if isinstance(grouping, str) and grouping in adata.obs:
        logger.info(f"Using {grouping} from adata.obs for clustering.")
        cluster_series = adata.obs[grouping]
    elif isinstance(grouping, str):
        if grouping not in ['cluster', 'knn']:
            raise ValueError("grouping must be either a column in adata.obs, 'cluster', 'knn', or a list of cluster labels.")
        else:
            if emb_key == "X_pca" and "X_pca" not in adata.obsm:
                logger.warning("X_pca does not exist in adata.obsm. Computing PCA.")
                sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor="seurat_v3")
                sc.tl.pca(adata, n_comps=50, use_highly_variable=True)
            elif emb_key is None or emb_key not in adata.obsm:
                raise ValueError(f"{emb_key} does not exist in adata.obsm.")
            else:
                logger.info(f"Using {emb_key} for computing {grouping}.")
            
            if grouping == 'cluster':
                emb = adata.obsm[emb_key]
                sc.pp.neighbors(adata, use_rep=emb_key)
                sc.tl.leiden(adata, resolution=1.0)
                cluster_series = pd.Series(adata.obs['leiden'])
    else:
        if len(grouping) != adata.shape[0]:
            raise ValueError("Length of grouping must match the number of cells.")
        cluster_series = pd.Series(grouping)

    # Compute KNN or clustering if not using an existing grouping from adata.obs
    expr_clus_frac = None
    if isinstance(grouping, str) and grouping == 'knn':
        emb = adata.obsm[emb_key]
        neighborhood = Neighborhood(emb=emb, k=k, use_faiss=use_faiss, use_ivf=use_ivf, metric=metric)
        core_samples = np.random.choice(np.arange(emb.shape[0]), size=min(knn_samples, emb.shape[0]), replace=False)
        knn_indices = neighborhood.get_knn(core_samples)
        expr_clus_frac = pd.DataFrame({
            f'knn_{i}': np.asarray((adata[knn, :].X > 0).mean(axis=0)).ravel()
            for i, knn in enumerate(knn_indices)
        }, index=adata.var_names)
    else:
        use_clus = cluster_series.value_counts()[cluster_series.value_counts() >= cluster_min_cell_num].index.tolist()
        expr_clus_frac = pd.DataFrame({
            cluster: np.asarray((adata[cluster_series == cluster, :].X > 0).mean(axis=0)).ravel()
            for cluster in use_clus
        }, index=adata.var_names)

    use_g = expr_clus_frac.index[expr_clus_frac.ge(min_cluster_expr_fraction).sum(axis=1) > 0]
    if n_top_genes is not None and len(use_g) < n_top_genes:
        logger.warning(f"Number of features robustly detected is less than number of wanted top features: {n_top_genes}.")
        n_top_genes = len(use_g)
    logger.info(f"Selecting informative features from {len(use_g)} robustly detected features.")

    expr_clus_frac = expr_clus_frac.loc[use_g]
    gene_clus_gini = expr_clus_frac.apply(gini_coefficient, axis=1)

    if gini_cut_qt is not None or gini_cut is not None:
        logger.info("Selecting informative features based on gini coefficient ...")
        if gini_cut is None:
            gini_cut = gene_clus_gini.quantile(gini_cut_qt)
            logger.info(f"Cut at gini quantile {gini_cut_qt} with value {gini_cut:.3f}")
        else:
            logger.info(f"Cut at gini value {gini_cut}")
        
        plt.figure(figsize=figsize)
        gene_clus_gini.hist(bins=100)
        plt.axvline(gini_cut, color='red', linestyle='dashed', linewidth=3)
        if save_path:
            file_suffix = f"{time.strftime('%b%d-%H%M')}"
            plt.savefig(f"{save_path}feature_gini_hist_{file_suffix}.png")
        else:
            plt.show()
        plt.close()

        include_g = gene_clus_gini[gene_clus_gini >= gini_cut].index.tolist()
    elif n_top_genes is not None:
        include_g = gene_clus_gini.nlargest(n_top_genes).index.tolist()
        logger.info(f"Selected top {n_top_genes} genes based on gini coefficient.")
    else:
        raise ValueError("Either gini_cut_qt, gini_cut, or n_top_genes must be specified.")

    logger.info(f"Returning {len(include_g)} informative features.")

    return include_g



def _stratified_choice(labels: np.ndarray, target: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified random sample of `target` indices preserving label proportions.

    Each group is allocated `round(target * group_size / N)` slots, clipped to
    that group's actual size, with a floor of 1 so no group is dropped. The
    realised sample size may differ from `target` by a handful of cells
    because of rounding and the per-group cap.
    """
    unique, sizes = np.unique(labels, return_counts=True)
    total = sizes.sum()
    alloc = np.maximum(1, np.round(target * sizes / total).astype(int))
    alloc = np.minimum(alloc, sizes)
    chunks = []
    for u, n in zip(unique, alloc):
        idx = np.where(labels == u)[0]
        chunks.append(rng.choice(idx, size=int(n), replace=False))
    return np.sort(np.concatenate(chunks))


_V3 = ("seurat_v3", "seurat_v3_paper")


def _check_loess_groups(data, batch_key):
    """Guard degenerate inputs before calling the native quadratic LOESS fit."""
    if batch_key is None:
        groups = [(None, range(data.n_obs))]
    else:
        labels = data.obs[batch_key]
        groups = labels.groupby(labels, observed=True, sort=False).indices.items()

    for name, rows in groups:
        group = "Pooled data" if name is None else f"Batch {name!r}"
        if len(rows) < 2:
            raise ValueError(f"{group} has fewer than two cells for LOESS.")
        # LOESS fits log variances only for nonconstant genes. Empty or tiny
        # inputs can abort the native backend before Python can catch an error.
        # Stop as soon as four varying genes are observed, usually in block one.
        low = high = None
        for start in range(0, len(rows), 64):
            part = data.X[rows[start:start + 64], :]
            if _issparse(part):
                part = part.toarray()
            a, b = part.min(axis=0), part.max(axis=0)
            low = a if low is None else np.minimum(low, a)
            high = b if high is None else np.maximum(high, b)
            if np.count_nonzero(high > low) >= 4:
                break
        else:
            raise ValueError(f"{group} has fewer than four varying genes for LOESS.")


def _is_loess_failure(error):
    # scikit-misc sometimes wraps the native diagnostic in a bytes value.
    message = str(error).lower()
    return isinstance(error, np.linalg.LinAlgError) or any(
        token in message for token in (
            "for loess", "loess fit", "reciprocal condition number", "svddc failed in l2fit",
            "near singularities", "pseudoinverse used", "zero-width neighborhood",
            "span is too small", "smoothing requires", "neighborhood radius",
        )
    )


def _select_hvgs(data, n_top, flavor, batch_key, batch_fallback):
    def rank(key):
        if flavor in _V3:
            _check_loess_groups(data, key)
        sc.pp.highly_variable_genes(data, n_top_genes=n_top, flavor=flavor, batch_key=key)
        return data.var_names[data.var["highly_variable"]].tolist()

    try:
        return rank(batch_key)
    except (ValueError, np.linalg.LinAlgError) as exc:
        if flavor not in _V3 or not _is_loess_failure(exc):
            raise
        if batch_key is None:
            raise RuntimeError(
                f"{flavor} LOESS failed on pooled cells ({exc}). Check the raw counts "
                "and the number of varying genes after filtering."
            ) from exc
        reason = f"{flavor} LOESS failed with batch_key={batch_key!r} ({exc})."
        if batch_fallback == "raise":
            raise RuntimeError(
                f"{reason} Inspect batch sizes, set min_batch_size or use batch_fallback='pooled'."
            ) from exc

    # Leave the exception handler before retrying so large per-batch working
    # arrays held by the traceback can be released. Reuse exactly the same sample.
    _warnings.warn(
        f"{reason} Retrying once with pooled cells (batch_key=None) on the same "
        "features and cells. Use batch_fallback='raise' to require batch-aware selection.",
        UserWarning, stacklevel=3,
    )
    try:
        return rank(None)
    except (ValueError, np.linalg.LinAlgError) as exc:
        if not _is_loess_failure(exc):
            raise
        raise RuntimeError(
            f"{reason} Pooled {flavor} LOESS also failed ({exc}). Check raw counts "
            "and the number of varying genes after filtering."
        ) from exc


def select_features(
    adata: ad.AnnData,
    n_top_features: Optional[int] = 2000,
    flavor: str = "seurat_v3",
    filter_gene_by_counts: Union[int, bool] = False,
    normalize: bool = False,
    log1p: bool = False,
    grouping: Union[str, pd.Series, List[str]] = "cluster",
    emb_key: str = "X_pca",
    k: int = 512,
    knn_samples: int = 100,
    gini_cut_qt: Optional[float] = None,
    save_path: Optional[Union[str, Path]] = None,
    figsize: tuple = (10, 3),
    subsample_frac: float = 1.0,
    random_state: int = 0,
    *,
    min_cells: int = 10,
    min_batch_size: int = 0,
    batch_key: Optional[str] = None,
    batch_fallback: str = "pooled",
) -> List[str]:
    """Select genes on a working copy and return names for `Concord(input_feature=...)`.

    Use counts for `seurat_v3` and `seurat_v3_paper`. Use log-normalized
    expression for `seurat`. Subsampling precedes gene and batch filters.
    Backed data is materialized for selection, including all rows by default.

    Args:
        adata: Cells by genes with unique variable names and expression in `X`.
        n_top_features: Requested number of genes, capped at the number retained.
            Use None to consider all retained genes.
        flavor: Scanpy highly variable gene method or `"iff"` for informative
            feature filtering by group detection frequencies.
        filter_gene_by_counts: Minimum total counts per gene. True means one.
        normalize: Normalize each retained cell to 10,000 counts before ranking.
        log1p: Apply log(1 + x) after optional normalization.
        grouping: IFF grouping column, cell labels, `"cluster"` or `"knn"`.
        emb_key: Embedding in `obsm` for IFF clustering or neighbors.
        k: Neighborhood size for IFF.
        knn_samples: Number of IFF neighborhood centers to sample.
        gini_cut_qt: Use this IFF Gini quantile in place of a top-gene cutoff.
        save_path: Destination prefix for the optional IFF histogram.
        figsize: Width and height of that histogram in inches.
        subsample_frac: Fraction in (0, 1]. With batches, sample proportionally
            with at least one cell per observed batch. Rounding can change the total.
        random_state: Seed for subsampling cells.
        min_cells: Keep genes detected in at least this many sampled cells.
            Set to zero to disable this filter.
        min_batch_size: Exclude smaller sampled batches from gene ranking only.
            Zero keeps every batch. Requires `batch_key` when positive.
        batch_key: Column of `obs` for stratified sampling and batch-aware
            Scanpy ranking. None pools cells. IFF uses `grouping` instead.
        batch_fallback: For Seurat v3 methods, `"pooled"` warns and retries
            once without batch labels if the local variance fit fails. The
            same filtered cells, genes, transformation and method are used.
            Set `"raise"` to stop on failure. Does not change training domains.

    Returns:
        Selected names in the input column order for Scanpy methods, or in
        IFF selection order. The caller's matrix and annotations are unchanged.

    Raises:
        ValueError: Invalid settings, missing labels, empty selection or invalid counts.
        RuntimeError: A Seurat v3 fit failed and pooling was disabled or unsuccessful.
    """
    if batch_fallback not in ("pooled", "raise"):
        raise ValueError("batch_fallback must be 'pooled' or 'raise'.")
    if not 0 < subsample_frac <= 1:
        raise ValueError("subsample_frac must be in (0, 1].")
    if n_top_features is not None and n_top_features < 1:
        raise ValueError("n_top_features must be positive or None.")
    if min_cells < 0 or min_batch_size < 0:
        raise ValueError("min_cells and min_batch_size must be nonnegative.")
    if not adata.var_names.is_unique or adata.var_names.hasnans:
        raise ValueError("Feature names must be unique and non-missing.")
    if not adata.n_obs or not adata.n_vars or adata.X is None:
        raise ValueError("Feature selection requires a nonempty expression matrix.")
    if flavor == "iff" and batch_key is not None:
        _warnings.warn("IFF ignores batch_key. Use grouping for IFF groups.", UserWarning, stacklevel=2)
        batch_key = None
    if min_batch_size and batch_key is None:
        raise ValueError("min_batch_size requires batch_key and a Scanpy flavor.")
    if batch_key is not None:
        if batch_key not in adata.obs:
            raise ValueError(f"batch_key {batch_key!r} not found in adata.obs.")
        if adata.obs[batch_key].isna().any():
            raise ValueError(f"Missing batch labels in adata.obs[{batch_key!r}].")

    selected = adata
    if subsample_frac < 1:
        target = int(subsample_frac * adata.n_obs)
        if batch_key is None:
            if not target:
                raise ValueError("subsample_frac selects zero cells.")
            # Match the published NumPy draw without resetting application RNG state.
            indices = np.random.RandomState(random_state).choice(adata.n_obs, target, replace=False)
        else:
            indices = _stratified_choice(
                adata.obs[batch_key].astype(str).to_numpy(), target, np.random.default_rng(random_state)
            )
        selected = adata[indices]
        if flavor == "iff" and not isinstance(grouping, str):
            grouping = np.asarray(grouping)[indices]
    if selected.n_obs > 100_000:
        logger.warning(
            f"Selecting features on {selected.n_obs} cells. Set subsample_frac explicitly "
            "to reduce the working set."
        )
    data = selected.to_memory() if adata.isbacked else selected.copy()
    if flavor in _V3:
        values = data.X.data if _issparse(data.X) else data.X
        if values.size:
            lo, hi = values.min(), values.max()
            if lo < 0 or not np.isfinite([lo, hi]).all():
                raise ValueError(f"{flavor} requires finite nonnegative counts in X.")
    if filter_gene_by_counts:
        sc.pp.filter_genes(data, min_counts=int(filter_gene_by_counts))
    if min_cells:
        sc.pp.filter_genes(data, min_cells=min_cells)
    if not data.n_vars:
        raise ValueError("No genes remain. Check min_cells and filter_gene_by_counts.")
    if min_batch_size:
        labels = data.obs[batch_key]
        keep = labels.map(labels.value_counts()).to_numpy() >= min_batch_size
        if not keep.any():
            raise ValueError("No batches meet min_batch_size after subsampling.")
        if not keep.all():
            logger.info(f"Excluding {(~keep).sum()} cells from feature selection only.")
            data = data[keep].copy()
    if normalize:
        sc.pp.normalize_total(data, target_sum=1e4)
    if log1p:
        sc.pp.log1p(data)

    n_top = data.n_vars if n_top_features is None else min(n_top_features, data.n_vars)
    if flavor != "iff":
        return _select_hvgs(data, n_top, flavor, batch_key, batch_fallback)
    return iff_select(
        adata=data, grouping=grouping, emb_key=emb_key, k=k, knn_samples=knn_samples,
        n_top_genes=n_top, gini_cut_qt=gini_cut_qt, save_path=save_path, figsize=figsize,
    )
