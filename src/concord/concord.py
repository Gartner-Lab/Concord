from pathlib import Path
import torch
import torch.nn.functional as F
from ._checkpoint import load_checkpoint, save_checkpoint
from .model.model import ConcordModel
from .model.knn import Neighborhood
from .utils.anndata_utils import ensure_categorical, check_adata_X, get_adata_basis
from .model.dataloader import DataLoaderManager 
from .model.chunkloader import ChunkLoader
from .utils.other_util import add_file_handler, set_seed
from .utils.value_check import validate_probability_dict_compatible
from .model.trainer import Trainer
from .model.augment import MaskNonZerosAugment, FeatureDropAugment
import numpy as np
import scanpy as sc
import pandas as pd
import copy
import warnings
from . import logger
from . import set_verbose_mode
import torch.nn as nn

class Config:
    def __init__(self, config_dict):
        for key, value in config_dict.items():
            setattr(self, key, value)

    def __getitem__(self, item):
        return getattr(self, item)

    def to_dict(self):
        def serialize(value):
            if isinstance(value, (torch.device, Path)):
                return str(value)
            if isinstance(value, (pd.Index, pd.CategoricalIndex)):
                return value.tolist()
            if isinstance(value, np.ndarray):
                return value.tolist()
            return value
        return {k: serialize(getattr(self, k))
                for k in dir(self)
                if not k.startswith('__') and not callable(getattr(self, k))}


def _epoch_metrics(chunks, phase):
    """Pool batch means across chunks, including a partially completed epoch."""
    passes = [chunk[phase] for chunk in chunks if chunk[phase] is not None]
    batches = sum(part["batches"] for part in passes)
    rows = [part["rows"] for part in passes]
    result = {f"{phase}_batches": batches,
              f"{phase}_rows": None if None in rows else sum(rows)}
    for name in ("loss", "clr", "mse", "classifier", "importance_penalty"):
        mean = None
        if len(passes) == 1:
            mean = passes[0][name]
        elif batches:
            mean = sum(part[name] * part["batches"] for part in passes) / batches
        result[f"{phase}_{name}"] = mean
    return result


class Concord:
    """Fit a contrastive encoder to cells and project new cells into the same space.

    Start with `fit_transform` for a new model. For inference, use `load` and
    `predict_adata`. The encoder takes variables in a fixed order. Its output
    has one row per cell and `latent_dim` columns.

    Attributes:
        adata (AnnData or None): Training object or working copy. Absent after loading.
        config (Config): Resolved options, ordered features and label vocabularies.
        model (ConcordModel or None): PyTorch model created during fitting or loading.
        history (list): One dictionary per completed or partially completed epoch.
            Empty after loading. Save it separately for later analysis.
        checkpoint_id (str or None): Identifier of the last saved or loaded pair.
    """
    def __init__(self, adata, save_dir='save/', copy_adata=False, verbose=False, **kwargs):
        """Configure an encoder. Training starts when you call `fit_transform`.

        Args:
            adata (AnnData): Cells in rows, unique feature names in `var_names` and
                expression in `X`. Pass prepared values or enable preprocessing.
            save_dir (str or Path or None): Directory for logs and checkpoint pairs.
                Use None to disable both kinds of file output.
            copy_adata (bool): Work on an in-memory copy to protect the input matrix
                and observation columns during preprocessing. Predictions are still
                written to the original object. Backed input requires False.
            verbose (bool): Show progress and informational messages. For identical
                sampling with progress on or off, set `legacy_verbose_sampling=False`.
            **kwargs (object): Named options from `get_default_params`. Pass the ordered
                feature names as `input_feature` and the training batch column as
                `domain_key`. Use `device="cpu"` to select the CPU explicitly.

        Raises:
            ValueError: An option is unknown or the input fails validation.
        """
        set_verbose_mode(verbose)
        self.verbose = verbose

        self._adata_original = adata # reference to the original AnnData object
        self._check_adata(adata, copy_adata)

        self.config = None
        self.loader = None
        self.model = None
        self.run = None
        self.checkpoint_id = None
        self.history = []
        self.sampler_kwargs = {}

        if save_dir is not None:
            self.save_dir = Path(save_dir)
            if not self.save_dir.exists():
                self.save_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.save_dir = None
            logger.warning("save_dir is None. Model and log files will not be saved.")

        self.default_params = dict(
            seed=0,
            legacy_verbose_sampling=True,
            input_feature=None,
            normalize_total=False, # default adata.X should be normalized
            log1p=False,
            batch_size=256,
            n_epochs=15,
            lr=1e-2,
            schedule_ratio=0.97,
            train_frac=1.0,
            latent_dim=100,
            encoder_dims=[1000],
            decoder_dims=[1000],
            element_mask_prob=0.4, 
            feature_mask_prob=0.3, 
            domain_key=None,
            class_key=None,
            domain_embedding_dim=8,
            covariate_embedding_dims={},
            use_decoder=False, # Default decoder usage
            decoder_final_activation='relu',
            decoder_weight=1.0,
            clr_temperature=0.4,
            clr_beta=1.0,  # Beta for NT-Xent loss
            clr_weight=1.0,
            use_classifier=False,
            classifier_weight=1.0,
            unlabeled_class=None,
            use_importance_mask=False,
            importance_penalty_weight=0,
            importance_penalty_type='L1',
            dropout_prob=0.0, # Default just SIMCLR augmentation, no internal dropout
            norm_type="layer_norm",  # Default normalization type
            knn_warmup_epochs=2, # Number of epochs to warm up KNN sampling
            sampler_knn=None, # Default neighborhood size, can be adjusted
            sampler_emb=None,
            sampler_domain_minibatch_strategy='proportional', # Strategy for domain minibatch sampling
            domain_coverage = None,
            dist_metric='euclidean',
            p_intra_knn=0.0,
            p_intra_domain=1.0,
            use_faiss=True,
            use_ivf=True,
            ivf_nprobe=10,
            pretrained_model=None,
            preload_dense=False,  # Whether to densify the data in memory
            compact_masks=False,  # Build dense training views from sparse entries on CPU
            num_workers=None,  # Number of workers for DataLoader
            chunked=False,
            chunk_size=10000,
            device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        )

        self.setup_config(**kwargs)
        set_seed(self.config.seed)

        self._check_input_format(self.adata)
        self._check_input_features()
        self._check_knn_sampler_settings()
        self._check_hcl_sampler_settings()
        self._check_importance_mask()
        self._check_domain_settings(self.adata)
        self._check_class_settings()
        self._check_covariate_settings()

        self.preprocessed = False
        

    def get_default_params(self):
        """Return the constructor defaults before overrides and input-dependent adjustments.

        Returns:
            dict: A shallow copy of the defaults. Inspect `config` for the fitted values.
        """
        return self.default_params.copy()
    

    def setup_config(self, **kwargs):
        """Build the configuration from defaults and named overrides.

        The constructor calls this before resolving features and categories. Create
        a new `Concord` instance to change the settings for a new experiment.

        Args:
            **kwargs (object): Constructor options to replace in the default configuration.

        Raises:
            ValueError: An option is unknown or compact masking is incompatible with the input.
        """
        # Start with the default parameters
        initial_params = self.default_params.copy()

        # Check if any of the provided parameters are not in the default parameters
        invalid_params = set(kwargs.keys()) - set(initial_params.keys())
        if invalid_params:
            raise ValueError(f"Invalid parameters provided: {invalid_params}")

        # Update with user-provided values (if any)
        initial_params.update(kwargs)

        config = Config(initial_params)
        if not isinstance(config.compact_masks, bool):
            raise ValueError("compact_masks must be True or False.")
        if config.compact_masks:
            from .model.compact import _validate_compact

            _validate_compact(self.adata, config)
        self.config = config


    def init_model(self, input_dim=None):
        """Create a fresh PyTorch model on the configured device.

        `fit_transform` does this automatically. Call it before `train` when
        training without immediate prediction. If `pretrained_model` is set, only
        weights with matching keys and tensor sizes transfer.

        Args:
            input_dim (int or None): Fallback width when neither the feature list nor
                training data is available.

        Raises:
            FileNotFoundError: The requested pretrained weights are absent.
            ValueError: The input width is unknown or no weights can transfer.
        """
        if self.config.input_feature is not None:
            input_dim = len(self.config.input_feature)
        elif self.adata is not None:
            input_dim = self.adata.shape[1]
        elif input_dim is not None:
            input_dim = input_dim
        else:
            raise ValueError("Input dimension must be specified either through config.input_feature, adata, or input_dim argument.")
        
        hidden_dim = self.config.latent_dim

        self.model = ConcordModel(input_dim, hidden_dim, 
                                  num_domains=self.config.num_domains,
                                  num_classes=self.config.num_classes,
                                  domain_embedding_dim=self.config.domain_embedding_dim,
                                  covariate_embedding_dims=self.config.covariate_embedding_dims,
                                  covariate_num_categories=self.config.covariate_num_categories,
                                  #encoder_append_cov=self.config.encoder_append_cov,
                                  encoder_dims=self.config.encoder_dims,
                                  decoder_dims=self.config.decoder_dims,
                                  decoder_final_activation=self.config.decoder_final_activation,
                                  #augmentation_mask_prob=self.config.augmentation_mask_prob,
                                  dropout_prob=self.config.dropout_prob,
                                  norm_type=self.config.norm_type,
                                  use_decoder=self.config.use_decoder,
                                  use_classifier=self.config.use_classifier,
                                  use_importance_mask=self.config.use_importance_mask).to(self.config.device)

        logger.info(f'Model loaded to device: {self.config.device}')
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f'Total number of parameters: {total_params}')

        if self.config.pretrained_model is not None:
            pretrained_model_path = Path(self.config.pretrained_model)
            if pretrained_model_path.exists():
                logger.info(f"Loading pre-trained model from {pretrained_model_path}")
                self.model.load_model(pretrained_model_path, self.config.device, strict=False)
            else:
                raise FileNotFoundError(f"Model file not found at {pretrained_model_path}")
            

    def init_trainer(self):
        """Create a trainer, optimizer and scheduler for the initialized model and loaders.

        `train` calls this after building the data loader. Calling it again resets
        optimizer state. The two augmented views use independent random masks.
        """
        logger.info("Augmentation probabilities:")
        logger.info(f" - Element mask probability: {self.config.element_mask_prob}")
        logger.info(f" - Feature mask probability: {self.config.feature_mask_prob}")

        if self.config.compact_masks:
            from .model.compact import CompactMask

            augment = CompactMask(self.config.element_mask_prob, self.config.feature_mask_prob)
        else:
            augment = nn.Sequential(
                MaskNonZerosAugment(p=self.config.element_mask_prob),
                FeatureDropAugment(p=self.config.feature_mask_prob)
            )

        self.trainer = Trainer(model=self.model,
                               data_structure=self.data_structure,
                               device=self.config.device,
                               logger=logger,
                               verbose=self.verbose,
                               legacy_verbose_sampling=self.config.legacy_verbose_sampling,
                               lr=self.config.lr,
                               schedule_ratio=self.config.schedule_ratio,
                               augment=augment,
                               share_mask_indices=self.config.preload_dense,
                               use_classifier=self.config.use_classifier, 
                               classifier_weight=self.config.classifier_weight,
                               unique_classes=self.config.unique_classes_code,
                               unlabeled_class=self.config.unlabeled_class_code,
                               use_decoder=self.config.use_decoder,
                               decoder_weight=self.config.decoder_weight,
                               clr_temperature=self.config.clr_temperature,
                               clr_beta=self.config.clr_beta,
                               clr_weight=self.config.clr_weight,
                               importance_penalty_weight=self.config.importance_penalty_weight,
                               importance_penalty_type=self.config.importance_penalty_type)


    def init_dataloader(self, adata=None, train_frac=1.0, use_sampler=True):
        """Build `loader` and `data_manager` from the current configuration.

        Args:
            adata (AnnData or None): Input with the fitted features and label columns.
                Defaults to the training object. Use `predict_adata` for new queries.
            train_frac (float): Fraction of observations to train on in each ordinary
                dataset or chunk. A split must leave at least two validation cells.
            use_sampler (bool): Draw training batches with the configured sampler.
                Set False to iterate through all rows for prediction.
        """
        adata_to_load = adata if adata is not None else self.adata

        # Retain the fitted label tables even if AnnData has dropped or reordered
        # categories in a view, chunk or validation split.
        levels = dict(getattr(self.config, "covariate_categories", {}))
        levels[self.config.domain_key] = self.config.unique_domains
        if self.config.use_classifier:
            labels = self.config.unique_classes.tolist()
            if self.config.unlabeled_class is not None:
                labels.append(self.config.unlabeled_class)
            levels[self.config.class_key] = labels

        self.data_manager, self.loader = self._make_loader(
            adata_to_load, train_frac, use_sampler,
            preprocessed=self.preprocessed and adata_to_load is self.adata,
            domain_key=self.config.domain_key, class_key=self.config.class_key,
            covariate_keys=list(self.config.covariate_embedding_dims), category_levels=levels,
        )
        self.data_structure = self.data_manager.data_structure
        if not self.config.chunked and adata_to_load is self.adata:
            self.preprocessed = True

    def _make_loader(self, adata, train_frac, use_sampler, *, preprocessed,
                     domain_key, class_key, covariate_keys, category_levels=None):
        """Build a loader without changing the fitted model or its training metadata."""
        manager = DataLoaderManager(
            domain_key=domain_key, class_key=class_key, covariate_keys=covariate_keys,
            category_levels=category_levels,
            feature_list=self.config.input_feature,
            normalize_total=self.config.normalize_total and not preprocessed,
            log1p=self.config.log1p and not preprocessed,
            batch_size=self.config.batch_size, train_frac=train_frac,
            use_sampler=use_sampler,
            sampler_emb=self.config.sampler_emb,
            sampler_knn=self.config.sampler_knn,
            sampler_domain_minibatch_strategy=self.config.sampler_domain_minibatch_strategy,
            domain_coverage=self.config.domain_coverage,
            dist_metric=self.config.dist_metric, 
            p_intra_knn=self.config.p_intra_knn, 
            p_intra_domain=self.config.p_intra_domain, 
            use_faiss=self.config.use_faiss, 
            use_ivf=self.config.use_ivf, 
            ivf_nprobe=self.config.ivf_nprobe, 
            preload_dense=self.config.preload_dense,
            num_workers=getattr(self.config, "num_workers", None),
            device=self.config.device
        )

        if self.config.chunked:
            loader = ChunkLoader(adata, manager, self.config.chunk_size)
        else:
            train, val, _ = manager.anndata_to_dataloader(adata)
            if use_sampler and self.config.compact_masks:
                from .model.compact import _CompactCollator

                # Validation and inference continue to receive ordinary dense batches.
                train.collate_fn = _CompactCollator(train.dataset)
            loader = [(train, val, np.arange(adata.shape[0]))]
        return manager, loader

    def train(self, save_model=True, patience=2):
        """Optimize an initialized model and record losses in `history`.

        Call `init_model` first. Each call builds fresh loaders and optimizer state
        and starts a new history. With validation, the weights from the best check
        are restored before saving. This method does not populate `obsm`.

        Args:
            save_model (bool): Save paired weights and configuration when `save_dir` is set.
            patience (int or None): Stop after this many consecutive checks without
                improvement. Zero stops at the first non-improving check. None disables
                early stopping. A chunked run checks after each trained chunk.
        """
        # Scope the log file to this training run, including failed runs. A model
        # constructed earlier must not keep receiving another model's records.
        set_verbose_mode(self.verbose)
        handler = add_file_handler(logger, self.save_dir / "run.log") if self.save_dir else None
        try:
            self._train(save_model, patience)
        finally:
            if handler is not None:
                logger.removeHandler(handler)
                handler.close()

    def _train(self, save_model, patience):
        if patience is not None and (not isinstance(patience, (int, np.integer)) or patience < 0):
            raise ValueError("patience must be a nonnegative integer or None.")
        if self.adata is None or self.adata.n_obs == 0:
            raise ValueError("Training requires a nonempty AnnData object.")
        if self.config.n_epochs < 1:
            raise ValueError("n_epochs must be positive.")
        self.history = []
        use_knn_sampler = self.config.p_intra_knn > 0
        original_p_intra_knn = self.config.p_intra_knn

        # A warm-up is needed ONLY if using the knn_sampler AND no initial embedding is provided.
        is_warmup_active = (
            use_knn_sampler and
            self.config.sampler_emb is None and
            self.config.knn_warmup_epochs > 0
        )

        if is_warmup_active:
            if self.config.knn_warmup_epochs >= self.config.n_epochs:
                raise ValueError("knn_warmup_epochs must be less than n_epochs.")
            logger.info(f"Starting {self.config.knn_warmup_epochs} warm-up epochs with k-NN sampling disabled.")
            self.config.p_intra_knn = 0.0
        else:
            self.config.knn_warmup_epochs = 0

        self.init_dataloader(train_frac=self.config.train_frac, use_sampler=True)
        self.init_trainer()

        best_val_loss = float('inf')
        best_model_state = None
        best_epoch = best_chunk = None
        checks_without_improvement = 0
        stop_training = False

        for epoch in range(self.config.n_epochs):
            logger.info(f'Starting epoch {epoch + 1}/{self.config.n_epochs}')

            # DYNAMIC KNN UPDATE (after warm-up is complete)
            if is_warmup_active and epoch == self.config.knn_warmup_epochs:
                logger.info("Warm-up complete. Computing k-NN graph on learned embeddings.")
                self.init_dataloader(self.adata, train_frac=1.0, use_sampler=False)
                embeddings, *_ = self.predict(self.loader)
                self.adata.obsm['X_concord_warmup'] = embeddings
                self.config.p_intra_knn = original_p_intra_knn
                self.config.sampler_emb = 'X_concord_warmup'
                # reinitiate the dataloader with the updated p_intra_knn
                self.init_dataloader(adata=self.adata, train_frac=self.config.train_frac, use_sampler=True)
                
            chunks = []
            for chunk_idx, (train_dataloader, val_dataloader, _) in enumerate(self.loader):
                logger.info(f'Processing chunk {chunk_idx + 1}/{len(self.loader)} for epoch {epoch + 1}')
                if train_dataloader is not None:
                    logger.info(f"Number of samples in train_dataloader: {len(train_dataloader.dataset)}")
                if val_dataloader is not None:
                    logger.info(f"Number of samples in val_dataloader: {len(val_dataloader.dataset)}")

                lr = float(self.trainer.optimizer.param_groups[0]["lr"])
                self.trainer.train_epoch(epoch, train_dataloader)
                val_loss = improved = None
                if val_dataloader is not None:
                    val_loss = self.trainer.validate_epoch(epoch, val_dataloader)
                    improved = val_loss < best_val_loss
                    if improved:
                        best_epoch, best_chunk = epoch + 1, chunk_idx + 1
                        best_val_loss = val_loss
                        best_model_state = copy.deepcopy(self.model.state_dict())
                        logger.info(f"New best model found at epoch {epoch + 1} with validation loss: {best_val_loss:.4f}")
                        checks_without_improvement = 0
                    else:
                        checks_without_improvement += 1
                        if patience is not None and checks_without_improvement >= patience:
                            logger.info(f"Early stopping after {checks_without_improvement} validation checks without improvement.")
                            stop_training = True

                chunks.append(dict(
                    chunk=chunk_idx + 1, lr=lr, train=self.trainer.last_train_metrics,
                    val=self.trainer.last_val_metrics, val_loss=val_loss, improved=improved,
                    checks_without_improvement=checks_without_improvement,
                ))
                if stop_training:
                    break

            self.trainer.scheduler.step()
            self.history.append(dict(
                epoch=epoch + 1, lr=chunks[0]["lr"],
                next_lr=float(self.trainer.optimizer.param_groups[0]["lr"]),
                **_epoch_metrics(chunks, "train"), **_epoch_metrics(chunks, "val"),
                best_epoch=best_epoch, best_chunk=best_chunk,
                best_val_loss=best_val_loss if best_epoch is not None else None,
                checks_without_improvement=checks_without_improvement,
                stopped_early=stop_training, chunks=chunks,
            ))
            if stop_training:
                break

        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            logger.info("Best model state loaded into the model before final save.")

        if save_model and self.save_dir is not None:
            self.checkpoint_id = save_checkpoint(self.save_dir, self.model, self.config.to_dict())
            logger.info(f"Saved checkpoint {self.checkpoint_id} in {self.save_dir}")
        elif save_model:
            logger.warning("save_dir is None. Skipping model/config saving.")



    def predict(self, loader, sort_by_indices=False, return_decoded=False, decoder_domain=None, return_class=True, return_class_prob=True):  
        """Run low-level inference over a prepared loader.

        Use `predict_adata` for feature alignment and automatic assignment to AnnData.

        Args:
            loader (DataLoader or list or ChunkLoader): Prediction batches or triples
                containing a loader, a validation loader and row positions.
            sort_by_indices (bool): Restore dataset order in a single loader.
                The wrapper restores global order across chunks automatically.
            return_decoded (bool): Request decoder output.
            decoder_domain (str or None): Use a known training domain for all rows.
            return_class (bool): Include classifier outputs when available.
            return_class_prob (bool): Include probabilities with class predictions.

        Returns:
            tuple: Embedding array, decoded matrix, predicted labels, probability
                DataFrame and observed labels, in that order. Unavailable outputs
                can be None.
        """
        self.model.eval()
        class_preds = []
        class_true = []
        class_probs = [] if return_class_prob else None
        embeddings = []
        decoded_mtx = []
        indices = []
        
        if isinstance(loader, list) or type(loader).__name__ == 'ChunkLoader':
            all_embeddings = []
            all_decoded = []
            all_class_preds = []
            all_class_probs = [] if return_class_prob else None
            all_class_true = []
            all_indices = []

            for chunk_idx, (dataloader, _, ck_indices) in enumerate(loader):
                logger.info(f'Predicting for chunk {chunk_idx + 1}/{len(loader)}')
                ck_embeddings, ck_decoded, ck_class_preds, ck_class_probs, ck_class_true = self.predict(dataloader, 
                                                                                        sort_by_indices=True, 
                                                                                        return_decoded=return_decoded, 
                                                                                        decoder_domain=decoder_domain,
                                                                                        return_class=return_class,
                                                                                        return_class_prob=return_class_prob)
                all_embeddings.append(ck_embeddings)
                all_decoded.append(ck_decoded) if return_decoded else None
                all_indices.extend(ck_indices)
                if ck_class_preds is not None:
                    all_class_preds.extend(ck_class_preds)
                if return_class_prob and ck_class_probs is not None:
                    all_class_probs.append(ck_class_probs)
                if ck_class_true is not None:
                    all_class_true.extend(ck_class_true)

            all_indices = np.array(all_indices)
            sorted_indices = np.argsort(all_indices)

            all_embeddings = np.concatenate(all_embeddings, axis=0)[sorted_indices]
            all_decoded = np.concatenate(all_decoded, axis=0)[sorted_indices] if all_decoded else None
            all_class_preds = np.array(all_class_preds)[sorted_indices] if all_class_preds else None
            all_class_true = np.array(all_class_true)[sorted_indices] if all_class_true else None
            if return_class_prob:
                all_class_probs = pd.concat(all_class_probs).iloc[sorted_indices].reset_index(drop=True) if all_class_probs else None
            
            return all_embeddings, all_decoded, all_class_preds, all_class_probs, all_class_true
        else:
            with torch.no_grad():
                if decoder_domain is not None:
                    logger.info(f"Projecting data back to expression space of specified domain: {decoder_domain}")
                    # map domain to actual domain id used in the model
                    decoder_domain_code = self.config.unique_domains.index(decoder_domain)
                    fixed_domain_id = torch.tensor([decoder_domain_code], dtype=torch.long, device=self.config.device)
                else:
                    if self.config.use_decoder:
                        logger.info("No domain specified for decoding. Using the same domain as the input data.")
                    fixed_domain_id = None
                
                for data in loader:
                    # Unpack data based on the provided structure
                    data_dict = {}
                    for key, value in data.items():
                        # Only the prediction outputs use row IDs and true labels.
                        if key not in ('idx', 'class') and isinstance(value, torch.Tensor):
                            data_dict[key] = value.to(self.config.device)
                        else:
                            # Keep non-tensor data as is (e.g., None for class_labels)
                            data_dict[key] = value

                    inputs = data_dict.get('input')
                    # Use fixed domain id if provided, and make it same length as inputs
                    domain_ids = data_dict.get('domain', None) if decoder_domain is None else fixed_domain_id.repeat(inputs.size(0))
                    class_labels = data_dict.get('class', None)
                    original_indices = data_dict.get('idx')
                    covariate_keys = [key for key in data_dict.keys() if key not in ['input', 'domain', 'class', 'idx']]
                    covariate_tensors = {key: data_dict[key] for key in covariate_keys}

                    if return_class and class_labels is not None:
                        class_true.extend(class_labels.cpu().numpy())

                    if sort_by_indices and original_indices is not None:
                        indices.extend(original_indices.cpu().numpy())

                    outputs = self.model(inputs, domain_ids, covariate_tensors, decode=return_decoded)
                    if 'class_pred' in outputs and return_class:
                        class_preds_tensor = outputs['class_pred']
                        class_preds.extend(torch.argmax(class_preds_tensor, dim=1).cpu().numpy()) # TODO May need fix
                        if return_class_prob:
                            class_probs.extend(F.softmax(class_preds_tensor, dim=1).cpu().numpy())
                    if 'encoded' in outputs:
                        embeddings.append(outputs['encoded'].cpu().numpy())
                    if 'decoded' in outputs and return_decoded:
                        decoded_mtx.append(outputs['decoded'].cpu().numpy())
                            

            if not embeddings:
                raise ValueError("No embeddings were extracted. Check the model and dataloader.")

            # Concatenate embeddings
            embeddings = np.concatenate(embeddings, axis=0)

            if decoded_mtx:
                decoded_mtx = np.concatenate(decoded_mtx, axis=0)

            # Convert predictions and true labels to numpy arrays
            class_preds = np.array(class_preds) if class_preds else None
            class_probs = np.array(class_probs) if return_class_prob and class_probs else None
            class_true = np.array(class_true) if class_true else None

            if sort_by_indices and indices:
                # Sort embeddings and predictions back to the original order
                indices = np.array(indices)
                sorted_indices = np.argsort(indices)
                embeddings = embeddings[sorted_indices]
                if return_decoded:
                    decoded_mtx = decoded_mtx[sorted_indices]
                if class_preds is not None:
                    class_preds = class_preds[sorted_indices]
                if return_class_prob and class_probs is not None:
                    class_probs = class_probs[sorted_indices]
                if class_true is not None:
                    class_true = class_true[sorted_indices]

            if return_class and self.config.unique_classes is not None:
                class_preds = self.config.unique_classes[class_preds] if class_preds is not None else None
                if class_true is not None:
                    mask = class_true != self.config.unlabeled_class_code
                    mapped_true = np.empty(len(class_true), dtype=object)
                    mapped_true[~mask] = self.config.unlabeled_class
                    mapped_true[mask] = self.config.unique_classes[class_true[mask]]
                    class_true = mapped_true
                if return_class_prob and class_probs is not None:
                    class_probs = pd.DataFrame(class_probs, columns=self.config.unique_classes)

            return embeddings, decoded_mtx, class_preds, class_probs, class_true



    def _add_results_to_adata(self, adata_to_update, results_tuple, output_key, decoder_domain=None):
        """A helper function to add prediction results to an AnnData object."""
        
        embeddings, decoded, class_preds, class_probs, class_true = results_tuple
        
        adata_to_update.obsm[output_key] = embeddings
        if decoded is not None and len(decoded) > 0:
            if decoder_domain is not None:
                save_key = f"{output_key}_decoded_{decoder_domain}"
            else:
                save_key = f"{output_key}_decoded"
            # A layer follows the caller's column order. A reconstruction over a
            # proper subset instead needs its own named feature axis.
            features = self.config.input_feature
            if features is None or adata_to_update.var_names.equals(pd.Index(features)):
                adata_to_update.layers[save_key] = decoded
            elif adata_to_update.n_vars == len(features):
                order = pd.Index(features).get_indexer(adata_to_update.var_names)
                if (order < 0).any():
                    raise ValueError("Cannot align decoded features to the supplied data.")
                adata_to_update.layers[save_key] = decoded[:, order]
            else:
                adata_to_update.obsm[save_key] = pd.DataFrame(
                    decoded, index=adata_to_update.obs_names, columns=features
                )
        
        if class_true is not None and len(class_true) > 0:
            adata_to_update.obs[f"{output_key}_class_true"] = class_true

        if class_preds is not None and len(class_preds) > 0:
            adata_to_update.obs[f"{output_key}_class_pred"] = class_preds
        
        if class_probs is not None and not class_probs.empty:
            class_probs.index = adata_to_update.obs.index
            # Rename columns and add all at once to avoid fragmentation
            prob_df = class_probs.rename(columns=lambda col: f"{output_key}_class_prob_{col}")
            # Repeated prediction with the same key replaces its probability columns.
            obs = adata_to_update.obs.drop(columns=prob_df.columns, errors="ignore")
            adata_to_update.obs = pd.concat([obs, prob_df], axis=1)

        logger.info(f"Predictions added to AnnData object with base key '{output_key}'.")


    def fit_transform(self, output_key="Concord", 
                     return_decoded=False, decoder_domain=None,
                     return_class=True, return_class_prob=True, 
                     save_model=True):
        """Train a fresh encoder and write results to the original `adata`.

        The embedding is stored in `adata.obsm[output_key]` in input cell order.
        This method returns None. To project cells with an existing fit, use
        `predict_adata`.

        Args:
            output_key (str): Embedding name and prefix for optional results.
            return_decoded (bool): Reconstruct expression with a fitted decoder.
                Output covering all genes goes to `layers` in query order. A subset
                goes to `obsm` as a DataFrame with model feature names.
            decoder_domain (str or None): Use one fitted domain for all reconstructions.
            return_class (bool): Write classifier labels to `obs` if a classifier is enabled.
            return_class_prob (bool): Also write one probability column per fitted class.
            save_model (bool): Save the model and its configuration if `save_dir` is set.
        """

        if return_decoded and not self.config.use_decoder:
            raise ValueError("Decoded output requires use_decoder=True.")
        self.init_model()
        self.train(save_model=save_model)
        if (self.config.preload_dense and torch.device(self.config.device).type == "cpu"
                and not self.config.chunked and self.config.train_frac == 1.0):
            # Reuse only this fit's full snapshot. A later query or explicit
            # loader rebuild must read X again in case the caller changed it.
            train, _, rows = self.loader[0]
            self.loader = [(self.data_manager.prediction_from_preload(train), None, rows)]
        else:
            self.init_dataloader(adata=self.adata, train_frac=1.0, use_sampler=False)
        
        results_tuple = self.predict(
            self.loader, 
            return_decoded=return_decoded, decoder_domain=decoder_domain,
            return_class=return_class, 
            return_class_prob=return_class_prob
        )
        
        # --- 4. SAVE RESULTS ---
        #self._add_results_to_adata(self.adata, results_tuple, output_key, decoder_domain=decoder_domain)

        # if self.copy_adata:
        #     logger.info("Copying results back to the original AnnData object.")
        self._add_results_to_adata(self._adata_original, results_tuple, output_key, decoder_domain=decoder_domain)
            

    def get_domain_embeddings(self):
        """Read the decoder's learned domain vectors. Requires a positive domain embedding width.

        Returns:
            pandas.DataFrame: One row per training domain, indexed by its label.
        """
        unique_domain_categories = self.config.unique_domains
        domain_labels = torch.tensor(range(len(unique_domain_categories)), dtype=torch.long).to(self.config.device)
        domain_embeddings = self.model.domain_embedding(domain_labels)
        domain_embeddings = domain_embeddings.cpu().detach().numpy()
        domain_df = pd.DataFrame(domain_embeddings, index=unique_domain_categories)
        return domain_df
    

    def get_covariate_embeddings(self):
        """Read the fitted covariate tables when category names are available.

        Returns:
            dict: One DataFrame per enabled covariate with fitted categories as rows.

        Raises:
            ValueError: A legacy checkpoint lacks the fitted category names.
        """
        covariate_dfs = {}
        for covariate_key in self.config.covariate_embedding_dims.keys():
            if covariate_key in self.model.covariate_embeddings:
                categories = getattr(self.config, "covariate_categories", {})
                if covariate_key not in categories:
                    raise ValueError(f"Checkpoint has no saved names for covariate {covariate_key!r}.")
                unique_covariate_categories = categories[covariate_key]
                covariate_labels = torch.tensor(range(len(unique_covariate_categories)), dtype=torch.long).to(self.config.device)
                covariate_embeddings = self.model.covariate_embeddings[covariate_key](covariate_labels)
                covariate_embeddings = covariate_embeddings.cpu().detach().numpy()
                covariate_df = pd.DataFrame(covariate_embeddings, index=unique_covariate_categories)
                covariate_dfs[covariate_key] = covariate_df
        return covariate_dfs


    def save_model(self, model, save_path):
        """Write a PyTorch state dictionary to a file, replacing an existing file.

        For a reloadable configuration and weights pair, use `save_model=True`
        in `fit_transform` or `train`.

        Args:
            model (torch.nn.Module): Model whose weights will be written.
            save_path (str or Path): Destination for the state dictionary.
        """
        torch.save(model.state_dict(), save_path)
        logger.info(f"Model saved to {save_path}")



    @classmethod
    def load(cls, model_dir: str, device=None, *, checkpoint_id=None) -> 'Concord':
        """Restore a trained encoder from a trusted checkpoint directory.

        This class method checks model keys and tensor shapes. It also checks the
        weight digest when stored in the configuration. The result is ready for
        `predict_adata`. Optimizer state, training data and history are absent.

        Args:
            model_dir (str or Path): Directory containing paired `config` and `final_model` files.
            device (str or torch.device or None): Override the saved device. Use `"cpu"`
                when loading a GPU fit on a machine without that device.
            checkpoint_id (str or None): Identifier printed or recorded at fit time.
                Omit to choose the complete pair with the newest configuration mtime.

        Returns:
            Concord: The fitted model, with its saved feature and category order.

        Raises:
            FileNotFoundError: No complete pair matches the request.
            ValueError: The recorded weight digest or feature count is inconsistent.
            RuntimeError: Parameter keys or shapes differ from the fitted model.
        """
        model_dir = Path(model_dir)
        selected_id, model_file, concord_args, sd = load_checkpoint(model_dir, checkpoint_id)
        logger.info(f"Loading checkpoint {selected_id} from {model_dir}")
        # Construct the architecture without invoking the partial transfer path.
        concord_args["pretrained_model"] = None
        if "encoder.0.weight" in sd:
            input_dim = sd["encoder.0.weight"].shape[1]
        else:
            raise KeyError("'encoder.0.weight' not found in checkpoint")
        
        concord_args.setdefault("legacy_verbose_sampling", True)
        concord_args.setdefault("compact_masks", False)
        features = concord_args.setdefault("input_feature", None)
        if features is not None and len(features) != input_dim:
            raise ValueError("Saved feature count does not match the encoder input dimension.")

        # Override device if specified by user
        if device:
            concord_args['device'] = device

        if 'unique_classes' in concord_args and isinstance(concord_args['unique_classes'], list):
            concord_args['unique_classes'] = pd.Index(concord_args['unique_classes'])
        if 'unique_classes_code' in concord_args and isinstance(concord_args['unique_classes_code'], list):
            concord_args['unique_classes_code'] = np.array(concord_args['unique_classes_code'])
        concord_args['device'] = torch.device(concord_args['device'])
        
        # Inference does not require the training AnnData.
        instance = cls.__new__(cls)
        instance.config = Config(concord_args)
        instance.save_dir = model_dir
        instance.adata = None  # No adata object at load time
        instance.verbose = False
        instance.preprocessed = False
        
        instance.checkpoint_id = selected_id
        instance.history = []
        instance.init_model(input_dim=input_dim)
        instance.model.load_state_dict(sd, strict=True)
        instance.model.eval()
        instance.pretrained_model = model_file
        instance.config.pretrained_model = model_file

        logger.info("Pre-trained Concord model loaded successfully.")
        
        return instance


    def predict_adata(self, adata_new: 'AnnData', 
                    output_key="Concord_pred",
                    return_decoded=False, 
                    domain_key=None,
                    decoder_domain=None,
                    return_class=True, return_class_prob=True):
        """Project new cells and write results to `adata_new` in its original row order.

        The query's `X` is preserved. If fitted preprocessing is enabled, it runs
        before selecting columns. Named checkpoints align columns automatically.
        For older unnamed checkpoints verify the original order yourself. Class
        labels are optional. Reusing an output key replaces its matching results.
        This method returns None.

        Args:
            adata_new (AnnData): Query with unique names and all fitted features.
            output_key (str): Embedding name in `obsm` and prefix for optional outputs.
            return_decoded (bool): Write a reconstruction to `layers` for all query
                genes or a named DataFrame in `obsm` for a subset. Supply all fitted
                decoder covariates.
            domain_key (str or None): Query column of fitted domain labels for decoding.
                Defaults to the training column.
            decoder_domain (str or None): Override the query domain with a known
                training domain and append its name to the reconstruction key.
            return_class (bool): Write predictions and any available observed labels to `obs`.
            return_class_prob (bool): Also write per-class probabilities to `obs`.

        Raises:
            ValueError: A required feature, domain or covariate is missing or ambiguous.
            RuntimeError: No model is fitted or loaded.
        """
        if self.model is None:
            raise RuntimeError("Model has not been loaded or initialized. Call Concord.load() first.")

        self._validate_features(adata_new.var_names, self.config.input_feature)
        if self.config.input_feature is None:
            if adata_new.n_vars != self.model.input_dim:
                raise ValueError("The query width differs from the legacy encoder input dimension.")
            warnings.warn(
                "This checkpoint has no saved feature names. Using positional order. "
                "Verify that query columns exactly match the original training order.",
                UserWarning, stacklevel=2,
            )
        if domain_key is not None and domain_key not in adata_new.obs:
            raise ValueError(f"Missing domain column {domain_key!r} in the query.")

        # Sampling is disabled. Only the decoder needs training-domain or covariate IDs.
        levels, covariates, query_domain = {}, [], None
        if return_decoded:
            if not self.config.use_decoder:
                raise ValueError("Decoded output requires a model trained with use_decoder=True.")
            query_domain, covariates, levels = self._decoder_columns(
                adata_new.obs, domain_key, decoder_domain
            )

        query = adata_new
        preprocessed = adata_new is self.adata and self.preprocessed
        transform = not preprocessed and (self.config.normalize_total or self.config.log1p)
        select = (self.config.input_feature is not None
                  and not adata_new.var_names.equals(pd.Index(self.config.input_feature)))
        if not self.config.chunked and (transform or select):
            if adata_new.isbacked:
                raise ValueError(
                    "This backed query needs preprocessing or feature alignment. "
                    "Use a chunked model or prepare matching in-memory input."
                )
            # Scanpy transforms X in place. Feature selection only reads X.
            # Exclude unrelated layers and graphs from either operation.
            query = sc.AnnData(
                X=adata_new.X.copy() if transform else adata_new.X,
                obs=adata_new.obs[list(levels)].copy(),
                var=pd.DataFrame(index=adata_new.var_names),
            )

        _, loader = self._make_loader(
            query, 1.0, False, preprocessed=preprocessed, domain_key=query_domain,
            class_key=None, covariate_keys=covariates, category_levels=levels,
        )
        embedding, decoded, classes, probabilities, _ = self.predict(
            loader, return_decoded=return_decoded, decoder_domain=decoder_domain,
            return_class=return_class, return_class_prob=return_class_prob,
        )
        # Query annotations may have absent or novel classes. They do not enter inference.
        truth = None
        if classes is not None and self.config.class_key in adata_new.obs:
            truth = adata_new.obs[self.config.class_key].to_numpy()
        self._add_results_to_adata(
            adata_new, (embedding, decoded, classes, probabilities, truth), output_key, decoder_domain
        )

    def _decoder_columns(self, obs, domain_key, decoder_domain):
        """Recover the embedding lookup tables without refitting any category codes."""
        levels = {}
        query_domain = None
        if decoder_domain is not None:
            if decoder_domain not in self.config.unique_domains:
                raise ValueError(f"Unknown decoder domain {decoder_domain!r}.")
        elif self.config.domain_embedding_dim > 0:
            key = domain_key if domain_key is not None else self.config.domain_key
            if key in obs:
                query_domain = key
                levels[key] = self.config.unique_domains
            elif self.config.num_domains > 1:
                raise ValueError("Provide a known domain_key or a fixed decoder_domain for decoding.")

        covariates = list(self.model.covariate_embeddings)
        for key in covariates:
            if key not in obs:
                raise ValueError(f"Missing decoder covariate {key!r}.")
            categories = getattr(self.config, "covariate_categories", {}).get(key)
            if categories is None:
                # Old configs only saved the number of categories.
                if (not isinstance(obs[key].dtype, pd.CategoricalDtype)
                        or len(obs[key].cat.categories) != self.config.covariate_num_categories[key]):
                    raise ValueError(f"Restore the complete training category order for {key!r}.")
                warnings.warn(
                    f"Legacy checkpoint has no category names for {key!r}. "
                    "Assuming the supplied categorical order matches training.",
                    UserWarning, stacklevel=3,
                )
                categories = obs[key].cat.categories.tolist()
            if key in levels and levels[key] != categories:
                raise ValueError(f"Conflicting domain and covariate mappings for {key!r}.")
            levels[key] = categories
        return query_domain, covariates, levels

    # Helper check methods:

    def _check_adata(self, adata: sc.AnnData, copy_adata: bool = True):
        if adata.isbacked:
            logger.info("Running CONCORD on a backed AnnData object. ")
            if not copy_adata:
                logger.warning("Input AnnData object is in backed mode. Preprocessing will not modify the file on disk.")
            
            if adata.is_view:
                raise ValueError(
                    "CONCORD does not support operating on a view of a backed AnnData object. "
                    "This is due to limitations in modifying on-disk data structures. \n"
                    "Please either use the full backed AnnData object directly, or load your "
                    "desired subset into memory first using `adata_view.to_memory()`."
                )
            
            self.adata = adata
        else:
            if copy_adata:
                logger.info("Creating a copy of the AnnData object to work on. Final results will be copied back.")
                self.adata = adata.copy()
            else:
                logger.info("Operating directly on the provided AnnData object. Object may be modified.")
                self.adata = adata

    def _check_input_format(self, adata: sc.AnnData):
        """Warn if counts look raw vs. normalized/log‑transformed."""
        detected_format = check_adata_X(adata)
        if detected_format == 'raw' and not self.config.normalize_total:
            logger.warning("Input data in adata.X appears to be raw counts. "
                           "CONCORD performs best on normalized and log-transformed data. "
                           "Consider setting normalize_total=True and log1p=True.")
        elif detected_format == 'normalized' and (self.config.normalize_total or self.config.log1p):
            logger.warning("Input data in adata.X appears to be already normalized, "
                           "but preprocessing flags (normalize_total or log1p) are set to True. "
                           "This may lead to unexpected results. Please ensure this is intended.")

    def _check_knn_sampler_settings(self):
        """Sanity‑check k‑NN sampling related parameters."""
        if self.config.p_intra_knn <= 0:
            return
        else: 
            logger.info("KNN sampling mode is enabled.")

        ncells = self.adata.n_obs
        if ncells > 100_000:
            logger.warning(f"Dataset contains {ncells} cells, which is large. "
                               "Using k-NN sampling may be computationally expensive and non-optimal. "
                               "We recommend using the HCL mode by setting `clr_beta = 1.0 or 2.0`, and setting `p_intra_knn = 0.0` to disable k-NN sampling.")
        if self.config.sampler_knn is None:
            self.config.sampler_knn = min(1000, ncells // 10)
            logger.info(f"Setting sampler_knn to {self.config.sampler_knn} to be 1/10 the number of cells in the dataset. You can change this value by setting sampler_knn in the configuration.")

        validate_probability_dict_compatible(self.config.p_intra_knn, "p_intra_knn")
        if self.config.train_frac < 1.0 and self.config.p_intra_knn > 0:
            logger.warning("kNN mode is currently not supported for training fraction less than 1.0, consider run in HCL mode. Setting p_intra_knn to 0.")
            self.config.p_intra_knn = 0
    
    def _check_hcl_sampler_settings(self):
        """Sanity-check HCL sampling related parameters."""
        if self.config.clr_beta > 0:
            logger.info(f"Using NT-Xent loss with beta={self.config.clr_beta}. This will apply hard-negative weighting to the contrastive loss.")
            if self.config.p_intra_domain < .95:
                logger.warning("Using NT-Xent loss with beta > 0 and p_intra_domain < 0.95 may lead to non-ideal batch correction. Consider setting p_intra_domain to 1.0 for best integration results.")
            logger.info("HCL (Contrastive learning with hard negative samples) mode is enabled.")

        if self.config.clr_temperature <= 0 or self.config.clr_temperature > 1:
            raise ValueError("clr_temperature must be in the range (0, 1]. "
                             "This is a scaling factor for the contrastive loss. "
                             "Consider setting it to a value between 0.2 to 0.6 for best results.")
        
    @staticmethod
    def _validate_features(names, required):
        if not names.is_unique or names.hasnans:
            raise ValueError("Feature names must be unique and non-missing.")
        if required is None:
            return
        features = pd.Index(required)
        if features.empty or not features.is_unique or features.hasnans:
            raise ValueError("Model features must be nonempty, unique and non-missing.")
        missing = features[~features.isin(names)]
        if len(missing):
            raise ValueError(f"Input is missing {len(missing)} model features, including {missing[:5].tolist()}.")

    def _check_input_features(self):
        """Freeze the actual feature order even if the caller selected all genes."""
        names = self.adata.var_names
        selected = self.config.input_feature
        if selected is None:
            selected = names
        elif isinstance(selected, (str, bytes, set, frozenset, dict)):
            raise ValueError("input_feature must be an ordered sequence of features.")
        else:
            selected = pd.Index(selected)
            if selected.dtype.kind in "iub":
                try:
                    selected = names[selected.to_numpy()]
                except IndexError as error:
                    raise ValueError("Invalid positional input_feature selection.") from error
        self._validate_features(names, selected)
        self.config.input_feature = selected.tolist()

    def _check_importance_mask(self):
        if self.config.use_importance_mask:
            logger.warning("Importance mask is enabled. This will apply differential weighting to features based on their importance. Note this feature is experimental.")
            if self.config.importance_penalty_weight == 0.0:
                logger.warning("Importance mask is enabled but importance_penalty_weight is set to 0.0. This will still cause differential weighting of features, but without penalty.")

    def _check_domain_settings(self, adata: sc.AnnData = None):
        if self.config.domain_key is not None:
            if(self.config.domain_key not in adata.obs.columns):
                raise ValueError(f"Domain key {self.config.domain_key} not found in adata.obs. Please provide a valid domain key.")
            ensure_categorical(adata, obs_key=self.config.domain_key, drop_unused=True)
        else:
            logger.warning("domain/batch information not found, all samples will be treated as from single domain/batch.")
            # Preserve caller annotations, including class and covariate names.
            # Reuse the same synthetic column when fitting this object again.
            reserved = {self.config.class_key, *self.config.covariate_embedding_dims}
            key = "tmp_domain_label"
            suffix = 0
            while key in reserved or key in adata.obs:
                if key not in reserved:
                    column = adata.obs[key]
                    if (isinstance(column.dtype, pd.CategoricalDtype)
                            and column.cat.categories.equals(pd.Index(["single_domain"]))
                            and not column.hasnans):
                        break
                suffix += 1
                key = f"tmp_domain_label_{suffix}"
            else:
                adata.obs[key] = pd.Categorical.from_codes(
                    np.zeros(adata.n_obs, dtype=np.int8), categories=["single_domain"]
                )
            self.config.domain_key = key
            self.config.p_intra_domain = 1.0

        self.config.unique_domains = adata.obs[self.config.domain_key].cat.categories.tolist()
        self.config.num_domains = len(adata.obs[self.config.domain_key].cat.categories)

        validate_probability_dict_compatible(self.config.p_intra_domain, "p_intra_domain")
        
        if self.config.num_domains == 1:
            logger.warning(f"Only one domain found in the data. Setting p_intra_domain to 1.0.")
            self.config.p_intra_domain = 1.0

    def _check_class_settings(self):
        if self.config.use_classifier:
            if self.config.class_key is None:
                raise ValueError("Cannot use classifier without providing a class key.")
            if(self.config.class_key not in self.adata.obs.columns):
                raise ValueError(f"Class key {self.config.class_key} not found in adata.obs. Please provide a valid class key.")
            ensure_categorical(self.adata, obs_key=self.config.class_key, drop_unused=True)

            cats = list(self.adata.obs[self.config.class_key].cat.categories)
            if self.config.unlabeled_class is not None:
                if self.config.unlabeled_class in cats:
                    # Reorder: remove unlabeled and append to end
                    cats.remove(self.config.unlabeled_class)
                    cats.append(self.config.unlabeled_class)
                    # Update the categorical with new order
                    self.adata.obs[self.config.class_key] = pd.Categorical(
                        self.adata.obs[self.config.class_key].values,  # Use .values to avoid index issues
                        categories=cats
                    )
                else:
                    raise ValueError(f"Unlabeled class {self.config.unlabeled_class} not found in the class key.")
            
            # Now set configs based on (possibly reordered) categories
            cats = self.adata.obs[self.config.class_key].cat.categories  # Reload after update
            self.config.unique_classes = pd.Index(cats)            
            self.config.unique_classes_code = np.arange(len(cats), dtype=int)
            if self.config.unlabeled_class is not None:
                self.config.unlabeled_class_code = len(cats) - 1
                self.config.unique_classes_code = self.config.unique_classes_code[:-1]
                self.config.unique_classes = self.config.unique_classes[:-1]
            else:
                self.config.unlabeled_class_code = None

            self.config.num_classes = len(self.config.unique_classes_code)
            if self.config.num_classes == 0:
                raise ValueError("Classifier training requires at least one labeled class.")
        else:
            self.config.unique_classes = None
            self.config.unique_classes_code = None
            self.config.unlabeled_class_code = None
            self.config.num_classes = None

    def _check_covariate_settings(self):
        self.config.covariate_num_categories = {}
        self.config.covariate_categories = {}
        for key in self.config.covariate_embedding_dims:
            if key not in self.adata.obs:
                raise ValueError(f"Missing covariate column {key!r}.")
            ensure_categorical(self.adata, obs_key=key, drop_unused=True)
            levels = self.adata.obs[key].cat.categories.tolist()
            self.config.covariate_categories[key] = levels
            self.config.covariate_num_categories[key] = len(levels)
