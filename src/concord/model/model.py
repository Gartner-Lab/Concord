import torch
import torch.nn as nn
from .build_layer import get_normalization_layer, build_layers
from .. import logger

class ConcordModel(nn.Module):
    """Encode a dense batch and optionally classify cells or reconstruct expression.

    The encoder consumes features only. When decoding, the model appends learned
    domain and covariate vectors to the latent representation. The classifier
    uses the unmodified latent representation. Prefer `Concord` for AnnData input.
    """
    def __init__(self, input_dim, hidden_dim, num_domains, num_classes,  
                 domain_embedding_dim=0, 
                 covariate_embedding_dims={},
                 covariate_num_categories={},
                 encoder_dims=[], decoder_dims=[], 
                 dropout_prob: float = 0.0, 
                 norm_type='layer_norm', 
                 #encoder_append_cov=False, 
                 use_decoder=True, decoder_final_activation='leaky_relu',
                 use_classifier=False, use_importance_mask=False):
        """Set the dimensions and optional heads of a PyTorch module.

        Args:
            input_dim (int): Number of input features in model order.
            hidden_dim (int): Latent width, called `latent_dim` by `Concord`.
            num_domains (int): Size of the domain vocabulary.
            num_classes (int or None): Number of classifier outputs.
            domain_embedding_dim (int): Width of the decoder's domain vectors.
            covariate_embedding_dims (dict): Covariate names mapped to embedding widths.
            covariate_num_categories (dict): Covariate names mapped to vocabulary sizes.
            encoder_dims (list): Widths of hidden layers before the latent representation.
            decoder_dims (list): Hidden layer widths for reconstruction.
            dropout_prob (float): Dropout probability within the network.
            norm_type (str): `layer_norm`, `batch_norm` or `none`.
            use_decoder (bool): Build the reconstruction head.
            decoder_final_activation (str): Output activation for reconstruction.
            use_classifier (bool): Build the classification head.
            use_importance_mask (bool): Learn a multiplicative weight for each feature.
        """
        super().__init__()

        # Encoder
        self.domain_embedding_dim = domain_embedding_dim 
        self.input_dim = input_dim
        self.use_classifier = use_classifier
        self.use_decoder = use_decoder
        self.use_importance_mask = use_importance_mask

        total_embedding_dim = 0
        if domain_embedding_dim > 0:
            self.domain_embedding = nn.Embedding(num_embeddings=num_domains, embedding_dim=domain_embedding_dim)
            total_embedding_dim += domain_embedding_dim

        self.covariate_embeddings = nn.ModuleDict()
        for key, dim in covariate_embedding_dims.items():
            if dim > 0:
                self.covariate_embeddings[key] = nn.Embedding(num_embeddings=covariate_num_categories[key], embedding_dim=dim)
                total_embedding_dim += dim

        # self.encoder_append_cov = encoder_append_cov
        # if self.encoder_append_cov :
        #     encoder_input_dim = input_dim + total_embedding_dim
        # else:
        #     encoder_input_dim = input_dim

        encoder_input_dim = input_dim

        logger.info(f"Encoder input dim: {encoder_input_dim}")
        if self.use_decoder:
            decoder_input_dim = hidden_dim + total_embedding_dim
            logger.info(f"Decoder input dim: {decoder_input_dim}")
        if self.use_classifier:
            classifier_input_dim = hidden_dim # decoder_input_dim 
            logger.info(f"Classifier input dim: {classifier_input_dim}")

        # Encoder
        if encoder_dims:
            self.encoder = build_layers(encoder_input_dim, hidden_dim, encoder_dims, dropout_prob, norm_type)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(encoder_input_dim, hidden_dim),
                get_normalization_layer(norm_type, hidden_dim),
                nn.LeakyReLU(0.1)
            )

        # Decoder
        if self.use_decoder:
            if decoder_dims:
                self.decoder = build_layers(decoder_input_dim, input_dim, decoder_dims, dropout_prob, norm_type, 
                                            final_layer_norm=False, final_layer_dropout=False, final_activation=decoder_final_activation)
            else:
                self.decoder = nn.Sequential(
                    nn.Linear(decoder_input_dim, input_dim)
                )

        # Classifier head
        if self.use_classifier:
            self.classifier = nn.Sequential(
                nn.Linear(classifier_input_dim, hidden_dim),
                get_normalization_layer(norm_type, hidden_dim),
                nn.LeakyReLU(0.1),
                nn.Linear(hidden_dim, num_classes)
            )

        self._initialize_weights()

        # Learnable mask for feature importance
        if self.use_importance_mask:
            self.importance_mask = nn.Parameter(torch.ones(input_dim))

    def forward(self, x, domain_labels=None, covariate_tensors=None, *, decode=True):
        """Compute latent coordinates and requested heads.

        Args:
            x (torch.Tensor): Batch of cells by features in fitted order.
            domain_labels (torch.Tensor or None): Integer domain codes for the decoder.
            covariate_tensors (dict or None): Covariate codes keyed by fitted name.
            decode (bool): Skip the reconstruction and category lookups when False.

        Returns:
            dict: `encoded` is always present. `decoded` contains reconstructions
                when requested and enabled. `class_pred` contains classifier logits.
        """

        out = {}   

        out['encoded'] = self.encode(x)

        if self.use_decoder and decode:
            x = out['encoded']
            embeddings = self.get_embeddings(domain_labels, covariate_tensors)
            if embeddings:
                x = torch.cat([x] + embeddings, dim=1)
            out['decoded'] = self.decoder(x)


        if self.use_classifier:
            x = out['encoded']
            # embeddings = self.get_embeddings(domain_labels, covariate_tensors)
            # if embeddings:
            #     x = torch.cat([x] + embeddings, dim=1)
            out['class_pred'] = self.classifier(x)

        return out

    def _initialize_weights(self):
        """Initializes model weights using Kaiming normal initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def freeze_encoder(self):
        """Freezes encoder weights to prevent updates during training."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def load_model(self, path, device, *, strict=True):
        """Load weights, optionally transferring only compatible layers for fine-tuning.

        Args:
            path (str or Path): Trusted PyTorch state dictionary.
            device (torch.device): Device for the loaded tensors.
            strict (bool): Require all parameter names and shapes to match. Set False
                to initialize only compatible layers of a new model.
        """
        state = torch.load(path, map_location=device, weights_only=True)
        if strict:
            self.load_state_dict(state, strict=True)
            return

        target = self.state_dict()
        compatible = {k: v for k, v in state.items()
                      if k in target and v.shape == target[k].shape}
        if not compatible:
            raise ValueError("No compatible parameters found for transfer.")
        skipped = sorted(set(state) - compatible.keys())
        missing = sorted(set(target) - compatible.keys())
        if skipped or missing:
            logger.warning(
                "Partial weight transfer. Skipped checkpoint keys %s. "
                "Kept initialized values for %s.", skipped, missing
            )
        self.load_state_dict(compatible, strict=False)

    def get_importance_weights(self):
        """
        Retrieves the learned importance weights for input features.

        Returns:
            torch.Tensor: The importance weights.
        """
        if self.use_importance_mask:
            #return torch.softmax(self.importance_mask, dim=0) * self.input_dim
            #return torch.relu(self.importance_mask)
            return torch.sigmoid(self.importance_mask)
        else:
            raise ValueError("Importance mask is not used in this model.")


    def encode(self, x):
        """Apply the optional importance mask and return latent coordinates for `x`.

        Args:
            x (torch.Tensor): Dense cells by features matrix.

        Returns:
            torch.Tensor: Latent coordinates in input row order.
        """
        if self.use_importance_mask:
            x = x * self.get_importance_weights()

        return self.encoder(x)
    

    def get_embeddings(self, domain_labels=None, covariate_tensors=None):
        """Look up conditioning vectors for the decoder.

        Args:
            domain_labels (torch.Tensor or None): Fitted integer domain codes.
            covariate_tensors (dict or None): Fitted integer codes by covariate name.

        Returns:
            list or None: Domain vectors followed by available covariate vectors, or
                None when no lookups were requested.
        """
        embeddings = []
        if self.domain_embedding_dim > 0 and domain_labels is not None:
            domain_embeddings = self.domain_embedding(domain_labels)
            embeddings.append(domain_embeddings)

        if covariate_tensors is not None:
            for key, tensor in covariate_tensors.items():
                if key in self.covariate_embeddings:
                    embeddings.append(self.covariate_embeddings[key](tensor))

        if embeddings:
            return embeddings
        return None


    