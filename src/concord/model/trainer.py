
import torch
from torch import nn, optim
from tqdm import tqdm
import sys
from contextlib import nullcontext
import logging
from .loss import NTXent_general, importance_penalty_loss
from .sampler import ConcordSampler
from .augment import _augment_views


class Trainer:
    """Train and validate a contrastive encoder with Adam.

    Each step creates independent views. Gradients flow through the first
    encoder pass. The second pass runs without gradient tracking. The most
    recent summaries are `last_train_metrics` and `last_val_metrics`.
    """
    def __init__(self, model, data_structure, 
                 device, logger, lr, schedule_ratio,
                 augment=None,
                 use_classifier=False, 
                 classifier_weight=1.0, 
                 unique_classes=None,
                 unlabeled_class=None,
                 use_decoder=True, decoder_weight=1.0, 
                 clr_temperature=0.5, clr_weight=1.0, clr_beta=0.0,
                 importance_penalty_weight=0, importance_penalty_type='L1', *,
                 verbose=None, legacy_verbose_sampling=True, share_mask_indices=False):
        """Initialize a training loop for an existing model.

        Args:
            model (ConcordModel): Encoder and optional heads.
            data_structure (list): Batch field names from the data manager.
            device (torch.device): Device holding the model and inputs.
            logger (logging.Logger): Destination for progress messages.
            lr (float): Initial Adam learning rate.
            schedule_ratio (float): Multiplicative StepLR factor.
            augment (callable): Required training view generator.
            use_classifier (bool): Enable supervised loss.
            classifier_weight (float): Scale cross-entropy loss.
            unique_classes (list or None): Codes of labeled classes.
            unlabeled_class (int or None): Code excluded from supervised loss.
            use_decoder (bool): Enable expression reconstruction.
            decoder_weight (float): Scale reconstruction error.
            clr_temperature (float): Temperature of similarity logits.
            clr_weight (float): Scale contrastive loss.
            clr_beta (float): Hard-negative weighting strength.
            importance_penalty_weight (float): Scale the optional per-gene penalty.
            importance_penalty_type (str): Penalty type, `L1` or `L2`.
            verbose (bool or None): Show progress, defaulting to the logger level.
            legacy_verbose_sampling (bool): Replay the historical extra sampler draw.
            share_mask_indices (bool): Allow the two built-in CPU views to share
                nonzero positions while drawing independent masks.
        """
        self.model = model
        self.data_structure = data_structure
        self.device = device
        self.logger = logger
        if augment is None:
            raise ValueError("Augmentation function must be provided.")
        self.augment = augment
        self.share_mask_indices = share_mask_indices
        self.use_classifier = use_classifier
        self.classifier_weight = classifier_weight
        self.unique_classes = unique_classes
        self.unlabeled_class = unlabeled_class 
        self.use_decoder = use_decoder
        self.decoder_weight = decoder_weight
        self.clr_weight = clr_weight
        self.clr_temperature = clr_temperature
        self.clr_beta = clr_beta
        self.importance_penalty_weight = importance_penalty_weight
        self.importance_penalty_type = importance_penalty_type

        self.classifier_criterion = nn.CrossEntropyLoss() if use_classifier else None
        self.mse_criterion = nn.MSELoss() if use_decoder else None

        self.clr_criterion = NTXent_general(temperature=self.clr_temperature, beta=self.clr_beta)

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=schedule_ratio)
        self.verbose = logger.isEnabledFor(logging.INFO) if verbose is None else verbose
        self.legacy_verbose_sampling = legacy_verbose_sampling
        self.last_train_metrics = None
        self.last_val_metrics = None

    def forward_pass(self, inputs, class_labels, domain_labels, covariate_tensors=None):
        """Compute weighted losses for two augmented views of a batch.

        Args:
            inputs (torch.Tensor or CompactBatch): Sampled rows in feature order.
            class_labels (torch.Tensor or None): Class codes for the supervised head.
            domain_labels (torch.Tensor): Domain codes for decoder conditioning.
            covariate_tensors (dict or None): Additional decoder codes.

        Returns:
            tuple: Total loss, classifier loss, reconstruction loss, contrastive
                loss and importance penalty, in that order.
        """

        # augment two views
        if self.share_mask_indices:
            x1, x2 = _augment_views(self.augment, inputs)
        else:
            x1 = self.augment(inputs)
            x2 = self.augment(inputs)

        outputs = self.model(x1, domain_labels, covariate_tensors)

        z1 = outputs['encoded']
        with torch.no_grad():
            z2 = self.model.encode(x2)

        loss_clr = self.clr_criterion(z1, z2)
        loss_clr *= self.clr_weight

        # Reconstruction loss
        decoded = outputs.get('decoded')
        loss_mse = self.mse_criterion(decoded, x1) * self.decoder_weight if decoded is not None else torch.tensor(0.0, device=self.device)

        # Classifier loss
        class_pred = outputs.get('class_pred')
        loss_classifier = torch.tensor(0.0, device=self.device)
        if class_pred is not None and class_labels is not None:
            labeled_mask = (class_labels != self.unlabeled_class).to(self.device) if self.unlabeled_class is not None else torch.ones_like(class_labels, dtype=torch.bool, device=self.device)
            if labeled_mask.sum() > 0:
                class_labels = class_labels[labeled_mask]
                class_pred = class_pred[labeled_mask]
                loss_classifier = self.classifier_criterion(class_pred, class_labels) * self.classifier_weight
            else:
                class_labels = None
                class_pred = None

        # Importance penalty loss
        if self.model.use_importance_mask:
            importance_weights = self.model.get_importance_weights()
            loss_penalty = importance_penalty_loss(importance_weights, self.importance_penalty_weight, self.importance_penalty_type)
        else:
            loss_penalty = torch.tensor(0.0, device=self.device)

        loss = loss_classifier + loss_mse + loss_clr + loss_penalty

        return loss, loss_classifier, loss_mse, loss_clr, loss_penalty, class_labels, class_pred

    def train_epoch(self, epoch, train_dataloader):
        """
        Runs one epoch of training.

        Args:
            epoch (int): Current epoch number.
            train_dataloader (DataLoader): Training data loader.

        Returns:
            float: Average training loss.
        """
        return self._run_epoch(epoch, train_dataloader, train=True)

    @torch.no_grad()
    def validate_epoch(self, epoch, val_dataloader):
        """
        Runs one epoch of validation.

        Args:
            epoch (int): Current epoch number.
            val_dataloader (DataLoader): Validation data loader.

        Returns:
            float: Average validation loss.
        """
        return self._run_epoch(epoch, val_dataloader, train=False)

    def _run_epoch(self, epoch, dataloader, train=True):
        if train:
            self.model.train()
            self.augment.train()
        else:
            self.model.eval()
            self.augment.eval()

        phase = "Training" if train else "Validation"
        header = f"Epoch {epoch} {phase}"
        total_loss, total_mse, total_clr, total_classifier, total_importance_penalty = 0.0, 0.0, 0.0, 0.0, 0.0
        preds, labels = [], []

        if self.verbose:
            total = None
            sampler = getattr(dataloader, "batch_sampler", None)
            if (self.legacy_verbose_sampling and isinstance(sampler, ConcordSampler)
                    and sampler.valid_batches is None):
                # Up to 1.0.13 the first progress-bar length query consumed a
                # complete draw before iteration. Preserve that trajectory explicitly.
                total = len(sampler._generate_batches())
            iterator = tqdm(
                dataloader, desc=header, total=total,
                position=0, leave=True, dynamic_ncols=True,
                disable=False                       # bar ON
            )
        else:
            print(header, file=sys.stdout, flush=True)
            iterator = dataloader                   # bar OFF     

        batches = 0
        rows = 0
        for data in iterator:
            batches += 1
            if train:
                self.optimizer.zero_grad()

            # Unpack data based on the provided structure
            data_dict = {}
            for key, value in data.items():
                # Row indices are metadata. The objective never consumes them.
                if key != 'idx' and isinstance(value, torch.Tensor):
                    data_dict[key] = value.to(self.device)
                else:
                    # Keep non-tensor data as is (like None for class_labels)
                    data_dict[key] = value

            inputs = data_dict['input']
            # A custom augmentation can take an opaque object. Avoid inspecting
            # the loader or consuming a second batch to determine its size.
            if rows is not None:
                shape = getattr(inputs, "shape", None)
                rows = rows + int(shape[0]) if shape else None
            domain_labels = data_dict.get('domain')
            class_labels = data_dict.get('class')
            covariate_keys = [key for key in data_dict.keys() if key not in ['input', 'domain', 'class', 'idx']]

            covariate_tensors = {key: data_dict[key] for key in covariate_keys}
            loss, loss_classifier, loss_mse, loss_clr, loss_penalty, class_labels, class_pred = self.forward_pass(
                inputs, class_labels, domain_labels, covariate_tensors
            )
            # Backward pass and optimization
            if train:
                loss.backward()
                self.optimizer.step()

            batch_loss = loss.item()
            total_loss += batch_loss
            total_mse += loss_mse.item()
            total_classifier += loss_classifier.item() if self.use_classifier else 0
            total_clr += loss_clr.item() 
            total_importance_penalty += loss_penalty.item() if self.model.use_importance_mask else 0

            if class_pred is not None and class_labels is not None:
                preds.extend(torch.argmax(class_pred, dim=1).cpu().numpy())
                labels.extend(class_labels.cpu().numpy())

            if self.verbose:  
                iterator.set_postfix(loss=f"{batch_loss:.3f}")
        
        if not batches:
            raise ValueError(
                f"No {phase.lower()} batches were produced. Check the split, domain sizes, "
                "chunk size and minimum batch size."
            )
        if train:
            self.scheduler.step()

        avg_loss, avg_mse, avg_clr, avg_classifier, avg_importance_penalty = self._compute_averages(
            total_loss, total_mse, total_clr, total_classifier, total_importance_penalty, batches
        )

        self.logger.info(
            f'Epoch {epoch:3d} | {"Train" if train else "Val"} Loss:{avg_loss:5.2f}, MSE:{avg_mse:5.2f}, '
            f'CLASS:{avg_classifier:5.2f}, CONTRAST:{avg_clr:5.2f}, IMPORTANCE:{avg_importance_penalty:5.2f}'
        )
        
        if self.use_classifier:
            self._log_classification(epoch, "train" if train else "val", preds, labels)

        # Reuse the exact batch averages from the log. Keep the scalar
        # return value for callers that manage scheduling and validation.
        metrics = dict(rows=rows, batches=batches, loss=avg_loss, mse=avg_mse,
                       clr=avg_clr, classifier=avg_classifier,
                       importance_penalty=avg_importance_penalty)
        if train:
            self.last_train_metrics = metrics
            self.last_val_metrics = None
        else:
            self.last_val_metrics = metrics
        return avg_loss


    def _compute_averages(self, total_loss, total_mse, total_clr, total_classifier, total_importance_penalty, dataloader_len):
        avg_loss = total_loss / dataloader_len
        avg_mse = total_mse / dataloader_len
        avg_clr = total_clr / dataloader_len
        avg_classifier = total_classifier / dataloader_len
        avg_importance_penalty = total_importance_penalty / dataloader_len
        return avg_loss, avg_mse, avg_clr, avg_classifier, avg_importance_penalty
    

    def _log_classification(self, epoch, phase, preds, labels):
        if not labels:
            self.logger.info(f"Epoch {epoch} has no labeled {phase} cells.")
            return
        from sklearn.metrics import classification_report, accuracy_score

        unique_classes_str = [str(cls) for cls in self.unique_classes]
        report = classification_report(
            y_true=labels, y_pred=preds, labels=self.unique_classes,
            output_dict=True, zero_division=0,
        )
        # Some sklearn versions omit 'accuracy' when a split lacks classes.
        accuracy = accuracy_score(labels, preds)
        precision = {label: metrics['precision'] for label, metrics in report.items() if label in unique_classes_str}
        recall = {label: metrics['recall'] for label, metrics in report.items() if label in unique_classes_str}
        f1 = {label: metrics['f1-score'] for label, metrics in report.items() if label in unique_classes_str}

        # Create formatted strings for logging
        precision_str = ", ".join([f"{label}: {value:.2f}" for label, value in precision.items()])
        recall_str = ", ".join([f"{label}: {value:.2f}" for label, value in recall.items()])
        f1_str = ", ".join([f"{label}: {value:.2f}" for label, value in f1.items()])

        # Log to console
        self.logger.info(
            f'Epoch: {epoch:3d} | {phase.capitalize()} accuracy: {accuracy:5.2f} | precision: {precision_str} | recall: {recall_str} | f1: {f1_str}')

        return accuracy, precision, recall, f1

    