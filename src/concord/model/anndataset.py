
import torch
from torch.utils.data import Dataset
from scipy.sparse import issparse
import numpy as np
import pandas as pd
import logging
logger = logging.getLogger(__name__)


class AnnDataset(Dataset):
    """Keep observation labels and row positions alongside an AnnData matrix.

    The ordinary loader reads the sampled rows on demand. Setting
    preload_dense=True also stores a dense float32 tensor in data.
    category_levels preserves the fitted label order when a split contains
    only some of the original classes, domains or covariate values.

    Use get_embedding to retrieve selected rows of X or a named embedding.
    This helper reads the supplied AnnData, even if data was preloaded.
    """

    def __init__(self, adata, domain_key='domain', class_key=None, covariate_keys=None,
                 preload_dense=False, *, category_levels=None):
        """Represent an AnnData matrix as a PyTorch dataset.

        Args:
            adata (AnnData): Input cells with expression in `X`.
            domain_key (str or None): Domain column. None assigns code zero to all rows.
            class_key (str or None): Optional supervised label column.
            covariate_keys (list or None): Observation columns for decoder conditioning.
            preload_dense (bool): Keep an owned dense float32 copy.
            category_levels (dict or None): Ordered training levels per label column.
        """
        self.adata = adata
        self.domain_key = domain_key
        self.class_key = class_key

        self.preload_dense = preload_dense
        self.covariate_keys = list(covariate_keys) if covariate_keys is not None else []
        
        self.data = self._preload(self.adata.X) if self.preload_dense else None

        # Slicing AnnData drops unused categories. Keep the vocabulary that was
        # used to initialize the model, including classes absent from this split.
        self.category_levels = dict(category_levels or {})

        def codes(key):
            values = self.adata.obs[key]
            categories = self.category_levels.get(key)
            if isinstance(values.dtype, pd.CategoricalDtype) and (
                categories is None or values.cat.categories.equals(pd.Index(categories))
            ):
                categorical = values.array
            else:
                categorical = pd.Categorical(values, categories=categories)
            self.category_levels[key] = categorical.categories
            encoded = categorical.codes
            if (encoded < 0).any():
                raise ValueError(f"Missing or unknown values in observation column {key!r}.")
            return torch.tensor(encoded, dtype=torch.long)

        self.domain_labels = (codes(self.domain_key) if self.domain_key is not None
                              else torch.zeros(len(self.adata), dtype=torch.long))
        self.class_labels = codes(self.class_key) if self.class_key is not None else None
        self.covariate_tensors = {key: codes(key) for key in self.covariate_keys}

        self.indices = np.arange(len(self.adata))
        logger.info(f"Initialized lightweight dataset with {len(self.indices)} samples.")
    

        
    @staticmethod
    def _preload(matrix):
        dense = matrix.toarray() if issparse(matrix) else matrix
        return torch.tensor(dense, dtype=torch.float32)

    @staticmethod
    def _scipy_to_torch_sparse(matrix):
        """
        Converts a Scipy sparse matrix to a PyTorch sparse COO tensor.
        """
        if not issparse(matrix):
            raise TypeError("Input matrix must be a SciPy sparse matrix.")
        
        # Convert to COO format
        coo = matrix.tocoo()
        
        # Create indices and values tensors
        indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
        values = torch.from_numpy(coo.data.astype(np.float32))
        
        return torch.sparse_coo_tensor(indices, values, torch.Size(coo.shape))


    def get_embedding(self, embedding_key, idx):
        """Read selected rows of `X` or a named `obsm` array as NumPy data.

        An integer returns one vector. A slice, sequence of positions or
        boolean mask returns a matrix in the requested order, including
        repeats. Only selected sparse rows are converted to dense.

        For disk-backed `X`, use an unsliced AnnData with dense or CSR
        storage. Pass row positions here to avoid materializing a view.
        """
        backed = embedding_key == "X" and self.adata.isbacked
        if embedding_key == "X":
            if backed and self.adata.is_view:
                raise ValueError("Pass the original backed AnnData and select rows with idx.")
            matrix = self.adata.X
            if matrix is None:
                raise ValueError("adata.X is missing.")
            if backed and getattr(matrix, "format", None) == "csc":
                raise ValueError("Backed CSC row selection can load all of X. Use backed CSR.")
        elif embedding_key in self.adata.obsm:
            matrix = self.adata.obsm[embedding_key]
        else:
            raise ValueError(f"Embedding key '{embedding_key}' not found in adata")

        n = matrix.shape[0]
        if isinstance(idx, slice):
            rows = np.arange(*idx.indices(n), dtype=np.intp)
        else:
            rows = np.asarray(idx)
        scalar = rows.ndim == 0
        if rows.dtype.kind == "b":
            if rows.shape != (n,):
                raise IndexError("A row mask must contain one boolean per observation.")
            rows = np.flatnonzero(rows)
        elif rows.ndim > 1 or (rows.size and rows.dtype.kind not in "iu"):
            raise IndexError("Use integer row positions or a boolean mask.")
        if rows.size and (np.any(rows >= n) or (rows.dtype.kind == "i" and np.any(rows < -n))):
            raise IndexError("Row index out of bounds.")
        rows = rows.astype(np.intp, copy=False).reshape(-1)
        if np.any(rows < 0):
            rows = np.where(rows < 0, rows + n, rows)

        # HDF5 fancy indexing requires increasing, unique positions.
        restore = None
        if backed and np.any(rows[1:] <= rows[:-1]):
            rows, restore = np.unique(rows, return_inverse=True)
        # Older AnnData releases also accepted sparse formats without row indexing.
        if issparse(matrix) and matrix.format not in ("csr", "csc"):
            matrix = matrix.tocsr()
        if isinstance(matrix, pd.DataFrame):
            batch = matrix.iloc[rows].to_numpy()
        else:
            batch = matrix[rows, :] if rows.size else matrix[:0, :]
            batch = batch.toarray() if issparse(batch) else np.asarray(batch)
        if restore is not None:
            batch = batch[restore]
        return batch[0] if scalar else batch

    def get_domain_labels(self, idx):
        """
        Retrieves the domain labels for a given index.

        Args:
            idx (int or list): Index or indices to retrieve.

        Returns:
            torch.Tensor: The domain labels.
        """
        if self.domain_labels is not None:
            return self.domain_labels[idx]
        return None
    

    def get_class_labels(self, idx):
        """Look up integer class codes in the fitted vocabulary.

        Args:
            idx (int or sequence): Requested rows.

        Returns:
            torch.Tensor or None: Class codes, or None when no class column was supplied.
        """
        if self.class_labels is not None:
            return self.class_labels[idx]
        return None
    

    def __len__(self):
        """
        Returns the number of samples in the dataset.

        Returns:
            int: The dataset size.
        """
        return self.adata.n_obs
    

    def __getitem__(self, idx):
        if self.preload_dense:
            # Return a complete dictionary for the sample.
            # PyTorch's default collator will stack these dicts into a batch.
            batch = {
                'input': self.data[idx],
                'domain': self.domain_labels[idx],
                'idx': torch.tensor(idx, dtype=torch.long)
            }
            if self.class_labels is not None:
                batch['class'] = self.class_labels[idx]

            for key, tensor in self.covariate_tensors.items():
                batch[key] = tensor[idx]
            
            return batch
        else:
            # Return only the index for the custom collator to handle.
            return idx


    def shuffle_indices(self):
        """
        Shuffles dataset indices.
        """
        np.random.shuffle(self.indices)


    def subset(self, idx):
        """
        Creates a subset of the dataset with the given indices.

        Args:
            idx (list): Indices of the subset.

        Returns:
            AnnDataset: A new AnnDataset instance containing only the selected indices.
        """
        # Create a new AnnDataset with only the selected idx
        subset_adata = self.adata[idx].copy()
        return type(self)(
            subset_adata, self.domain_key, self.class_key, self.covariate_keys,
            self.preload_dense, category_levels=self.category_levels,
        )


class _PreloadedDataset(AnnDataset):
    """Internal CPU dataset for loaders that accept a dictionary for the entire batch."""

    @staticmethod
    def _preload(matrix):
        if issparse(matrix):
            # A fresh dense array can back the CPU tensor directly. Store whole
            # cells together even when the source is column-compressed.
            if getattr(matrix, "has_canonical_format", False):
                dense = matrix.toarray(order="C")
            else:
                # Preserve the source's duplicate summation order.
                dense = np.ascontiguousarray(matrix.toarray())
            return torch.as_tensor(dense, dtype=torch.float32)
        if isinstance(matrix, np.ndarray):
            # Isolate the preloaded snapshot from subsequent AnnData writes.
            return torch.from_numpy(np.array(matrix, dtype=np.float32, order="C", copy=True))
        return torch.tensor(matrix, dtype=torch.float32)

    def __getitems__(self, indices):
        idx = torch.as_tensor(indices, dtype=torch.long, device=self.data.device)
        batch = {
            "input": self.data.index_select(0, idx),
            "domain": self.domain_labels.index_select(0, idx),
            "idx": idx,
        }
        if self.class_labels is not None:
            batch["class"] = self.class_labels.index_select(0, idx)
        for key, values in self.covariate_tensors.items():
            batch[key] = values.index_select(0, idx)
        return batch
