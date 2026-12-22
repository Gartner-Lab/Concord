import torch
from .sampler import ConcordSampler
from .anndataset import AnnDataset, _PreloadedDataset
from .knn import Neighborhood
from ..utils.anndata_utils import get_adata_basis
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, default_collate
import numpy as np
import pandas as pd
from scipy.sparse import issparse
import scanpy as sc
import os
import logging

logger = logging.getLogger(__name__)


class _ValidationBatchSampler(BatchSampler):
    """Append a singleton tail to the preceding batch so it has negatives."""

    def __iter__(self):
        pending = None
        for rows in super().__iter__():
            if len(rows) == 1 and pending is not None:
                pending.extend(rows)
            else:
                if pending is not None:
                    yield pending
                pending = rows
        if pending is not None:
            yield pending

    def __len__(self):
        return super().__len__() - int(len(self.sampler) % self.batch_size == 1)


def _collate_preloaded(batch):
    # PyTorch versions without batched dataset access still yield individual rows.
    return batch if isinstance(batch, dict) else default_collate(batch)


class AnnDataCollator:
    """
    A callable class to act as the collate_fn for the DataLoader.
    This is pickleable and works with multiple workers.
    """
    def __init__(self, dataset):
        self.dataset = dataset

    def __call__(self, batch_indices):
        # batch_indices is a list of indices from __getitem__
        idx = np.array(batch_indices, dtype=np.int64)

        # 1. Efficiently slice the sparse matrix for the whole batch
        X_batch = self.dataset.adata.X[idx]

        # 2. Convert the entire batch slice to dense at once
        if issparse(X_batch):
            X_batch = X_batch.toarray()
        
        # 3. Convert to tensor
        X_tensor = torch.as_tensor(X_batch, dtype=torch.float32)

        # Prepare other items in the batch
        domain_tensor = self.dataset.domain_labels[idx]
        
        class_tensor = None
        if self.dataset.class_labels is not None:
            class_tensor = self.dataset.class_labels[idx]
            
        covariate_tensors = {key: tensor[idx] for key, tensor in self.dataset.covariate_tensors.items()}

        # Return a dictionary compatible with your model's forward pass
        batch = {
            'input': X_tensor,
            'domain': domain_tensor,
            'class': class_tensor,
            'idx': torch.from_numpy(idx)
        }
        batch.update(covariate_tensors)
        
        return batch
    

class DataLoaderManager:
    """Prepare AnnData and build training, validation or prediction loaders.

    The manager normalizes and transforms the full feature space when requested,
    then selects columns in model order. Each split keeps the fitted label codes.
    Its low-level defaults differ from the `Concord` constructor.
    """
    def __init__(self, 
                 domain_key, 
                 class_key=None, 
                 covariate_keys=None,
                 feature_list=None,
                 normalize_total=True,  # Simplified parameter
                 log1p=True,            # Simplified parameter
                 batch_size=32, 
                 train_frac=0.9,
                 use_sampler=True,
                 sampler_knn=300, 
                 sampler_emb=None,
                 sampler_domain_minibatch_strategy='proportional',
                 domain_coverage=None,
                 p_intra_knn=0.3, 
                 p_intra_domain=1.0,
                 dist_metric='euclidean',
                 use_faiss=True, 
                 use_ivf=False,
                 ivf_nprobe=8,
                 preload_dense=False,
                 num_workers=None,
                 device=None, *, category_levels=None):
        """Configure preprocessing, sampling, splitting and worker behavior.

        Use `anndata_to_dataloader` to build an ordinary loader. For preprocessed
        input, explicitly set `normalize_total=False` and `log1p=False`. Set
        `p_intra_knn=0` to disable neighborhood sampling. `category_levels` carries
        ordered training labels into subsets.
        """
        self.domain_key = domain_key
        self.class_key = class_key
        self.covariate_keys = covariate_keys
        self.category_levels = category_levels
        self.feature_list = feature_list
        self.normalize_total = normalize_total
        self.log1p = log1p
        self.batch_size = batch_size
        self.train_frac = train_frac
        self.use_sampler = use_sampler
        self.sampler_emb = sampler_emb
        self.sampler_knn = sampler_knn
        self.sampler_domain_minibatch_strategy = sampler_domain_minibatch_strategy
        self.domain_coverage = domain_coverage
        self.p_intra_knn = p_intra_knn
        self.p_intra_domain = p_intra_domain
        self.use_faiss = use_faiss
        self.use_ivf = use_ivf
        self.ivf_nprobe = ivf_nprobe
        self.dist_metric = dist_metric
        
        self.preload_dense = preload_dense
        self._automatic_workers = num_workers is None
        if num_workers is None:
            # Use 0 worker for in-memory, otherwise use available cores
            self.num_workers = 0 if preload_dense else min(4, os.cpu_count() or 1)
        else:
            # Allow user to override
            self.num_workers = num_workers
        self.device = device


        # Dynamically set based on adata
        self.adata = None
        self.data_structure = None
        self.neighborhood = None
        self.train_sampler = None
        self.val_sampler = None

        self.data_structure = self._get_data_structure()

    
    def _get_data_structure(self):
        """
        Determines the structure of the data to be returned by the dataset.
        This logic is now owned by the manager, not the dataset.
        """
        structure = ['input']
        if self.domain_key is not None:
            structure.append('domain')
        if self.class_key is not None:
            structure.append('class')
        if self.covariate_keys:
            structure.extend(self.covariate_keys)
        structure.append('idx')
        return structure
    

    def compute_neighborhood(self, adata, emb_key): # Pass adata and emb_key
        """Build and store the neighbor index in `self.neighborhood`.

        Args:
            adata (AnnData): Cells in the order used for sampling.
            emb_key (str): Key for the search coordinates in `obsm`, a layer, or `"X"`.
        """
        logger.info(f"Computing k-NN graph using embedding from '{emb_key}'...")
        emb = get_adata_basis(adata, basis=emb_key)
        self.neighborhood = Neighborhood(
            emb=emb, k=self.sampler_knn, use_faiss=self.use_faiss, 
            use_ivf=self.use_ivf, ivf_nprobe=self.ivf_nprobe, metric=self.dist_metric
        )


    def build_sampler(self, SamplerClass, indices=None, neighborhood=None):
        """Create a sampler using the stored domain IDs and configured probabilities.

        Args:
            SamplerClass (type): Sampler constructor, typically `ConcordSampler`.
            indices (array or None): Optional subset of rows in loader order.
            neighborhood (Neighborhood or None): Neighbor index for those rows.

        Returns:
            ConcordSampler: A sampler whose indices refer to positions in the subset.
        """
        domain_ids = self.domain_ids if indices is None else self.domain_ids[indices]
        sampler = SamplerClass(
            batch_size=self.batch_size, 
            domain_ids=domain_ids, 
            p_intra_knn=self.p_intra_knn, 
            p_intra_domain=self.p_intra_domain,
            domain_minibatch_strategy=self.sampler_domain_minibatch_strategy,
            domain_coverage=self.domain_coverage,
            neighborhood=neighborhood,
            device=self.device
        )
        return sampler


    def prediction_from_preload(self, train):
        """Visit a full training snapshot once in order without another dense copy."""
        self.use_sampler = False
        self.train_sampler = None
        self.neighborhood = None
        self.normalize_total = self.log1p = False
        return DataLoader(
            train.dataset,
            batch_size=self.batch_size,
            collate_fn=train.collate_fn,
            num_workers=train.num_workers,
            pin_memory=train.pin_memory,
        )

    def anndata_to_dataloader(self, adata):
        """Prepare one matrix and construct loaders using this manager's settings.

        Args:
            adata (AnnData): Input with configured feature names and observation columns.
                Requested preprocessing can modify `X` in place.

        Returns:
            tuple: Training or prediction DataLoader, optional validation DataLoader
                and ordered batch field names. A singleton validation tail joins the
                preceding batch.
        """
        self.adata = adata
        workers = self.num_workers
        if adata.isbacked:
            if workers and not self._automatic_workers:
                raise ValueError("Use num_workers=0 with a shared backed AnnData file.")
            workers = 0
        logger.info(f"Using {workers} DataLoader workers.")
        if self.use_sampler:
            if not 0 < self.train_frac <= 1:
                raise ValueError("train_frac must be in (0, 1].")
            if self.batch_size < 2:
                raise ValueError("Contrastive training requires batch_size >= 2.")
            train_size = int(self.train_frac * len(adata))
            if train_size == 0:
                raise ValueError("The training split is empty. Increase train_frac or the input size.")
            if self.train_frac < 1 and len(adata) - train_size < 2:
                raise ValueError("Validation requires at least two cells. Adjust train_frac or use 1.0.")

        if self.normalize_total:
            logger.info("Normalizing total counts per cell...")
            sc.pp.normalize_total(self.adata, target_sum=1e4, inplace=True)
        
        if self.log1p:
            logger.info("Log1p transforming data...")
            sc.pp.log1p(self.adata)

        # Normalize across all original columns before selecting model features.
        # Matching columns already have the right order, including backed input.
        if self.feature_list is not None and not self.adata.var_names.equals(pd.Index(self.feature_list)):
            logger.info(f"Selecting {len(self.feature_list)} features in model order.")
            self.adata = self.adata[:, self.feature_list].copy()
            if issparse(self.adata.X):
                self.adata.X.sort_indices()

        on_cpu = self.device is None or torch.device(self.device).type == "cpu"
        dataset_type = _PreloadedDataset if self.preload_dense and on_cpu else AnnDataset
        dataset = dataset_type(
            self.adata, domain_key=self.domain_key, class_key=self.class_key,
            covariate_keys=self.covariate_keys, preload_dense=self.preload_dense,
            category_levels=self.category_levels,
        )
        self.domain_labels = self.adata.obs[self.domain_key] if self.domain_key is not None else None
        self.domain_ids = dataset.domain_labels.to(self.device)

        if self.preload_dense:
            logger.info("Loading all data into memory for fast access. This may consume a lot of RAM. If you run out of memory, please set `preload_dense=False`.")
        else:
            logger.info("Using AnnData collator for batching. This is more memory efficient but may slightly reduce speed. Set `preload_dense=True` to load all data into memory for faster access.")

        if self.use_sampler:
            if self.train_frac == 1.0:
                if self.p_intra_knn > 0.0:
                    self.compute_neighborhood(self.adata, self.sampler_emb)

                if self.preload_dense:
                    train_collate = _collate_preloaded
                else:
                    train_collate = AnnDataCollator(dataset)
                self.train_sampler = self.build_sampler(ConcordSampler, neighborhood=self.neighborhood)
                train_dataloader = DataLoader(dataset, batch_sampler=self.train_sampler, 
                                              num_workers=workers,
                                              collate_fn=train_collate,
                                              pin_memory=True)
                val_dataloader = None
            else:
                indices = np.arange(len(dataset))
                np.random.shuffle(indices)
                train_indices = indices[:train_size]
                val_indices = indices[train_size:]
                train_dataset = dataset.subset(train_indices)
                val_dataset = dataset.subset(val_indices)

                self.train_sampler = self.build_sampler(ConcordSampler, indices=train_indices, neighborhood=None)
                if self.preload_dense:
                    train_collate = _collate_preloaded
                    val_collate = _collate_preloaded
                else:
                    train_collate = AnnDataCollator(train_dataset)
                    val_collate   = AnnDataCollator(val_dataset)
                train_dataloader = DataLoader(train_dataset, batch_sampler=self.train_sampler, 
                                              num_workers=workers,
                                              collate_fn=train_collate,
                                              pin_memory=True)
                
                if len(val_dataset) % self.batch_size == 1:
                    batches = _ValidationBatchSampler(
                        RandomSampler(val_dataset), self.batch_size, drop_last=False
                    )
                    validation_options = {"batch_sampler": batches}
                else:
                    validation_options = {"batch_size": self.batch_size, "shuffle": True}
                val_dataloader = DataLoader(
                    val_dataset, num_workers=workers, collate_fn=val_collate,
                    pin_memory=True, **validation_options,
                )
        else: 
            if self.preload_dense:
                train_collate = _collate_preloaded
            else:
                train_collate = AnnDataCollator(dataset)
            train_dataloader = DataLoader(
                dataset, batch_size=self.batch_size, num_workers=workers,
                collate_fn=train_collate, pin_memory=True,
            )
            val_dataloader = None

        return train_dataloader, val_dataloader, self.data_structure




