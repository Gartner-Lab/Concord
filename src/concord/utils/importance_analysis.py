import torch
import pandas as pd

def compute_feature_importance(model, input_tensors, layer_index):
    """Average input gradients of individual encoder units across cells.

    Use a fitted model in evaluation mode and a fresh floating-point input
    tensor in training feature order. This operation uses autograd and clears
    gradients. It measures local sensitivity of the model.

    Args:
        model (ConcordModel): Fitted PyTorch model, accessible as `fitted.model`.
        input_tensors (torch.Tensor): Cells by input features on the model device.
        layer_index (int): Zero-based module index in `model.encoder`.

    Returns:
        numpy.ndarray: Input features by units of the selected layer.
    """

    if layer_index >= len(model.encoder):
        raise ValueError(f"layer_index {layer_index} is greater than the total number of layers in the encoder {len(model.encoder)}")

    input_tensors.requires_grad = True
    x = input_tensors

    if model.use_importance_mask:
        importance_weights = model.get_importance_weights()
        x = x * importance_weights

    # Forward pass until the specified layer
    for idx, layer in enumerate(model.encoder):
        x = layer(x)
        if idx == layer_index:
            break

    encoded_output = x
    n_input_features = input_tensors.size(1)
    n_encoded_neurons = encoded_output.size(1)

    importance_matrix = torch.zeros((n_input_features, n_encoded_neurons))

    for i in range(n_encoded_neurons):  # Iterate over each encoded neuron
        model.zero_grad()
        encoded_output[:, i].sum().backward(retain_graph=True)
        importance_matrix[:, i] = input_tensors.grad.mean(dim=0)
        input_tensors.grad.zero_()

    return importance_matrix.cpu().numpy()






def prepare_ranked_list(importance_matrix, adata, expr_level=False):
    """Rank features by decreasing signed gradient for each encoder unit.

    Args:
        importance_matrix (numpy.ndarray): Features by neuron, in the same order as `adata`.
        adata (AnnData): Data restricted to the fitted features in model order.
        expr_level (bool): Also compute mean expression and detection fraction from sparse `X`.

    Returns:
        dict: DataFrames with `Gene` and `Importance` columns, keyed by `Neuron <index>`.
    """
    # Convert the importance matrix to a DataFrame
    encoded_neuron_names = [f'Neuron {i}' for i in range(importance_matrix.shape[1])]
    input_features = adata.var_names
    df_importance = pd.DataFrame(importance_matrix, index=input_features, columns=encoded_neuron_names)
    if expr_level:
        # Compute expression level of each gene
        expr_levels = adata.X.mean(axis=0).A1
        nonzero_levels = (adata.X > 0).mean(axis=0).A1
        df_importance['Expression Level'] = expr_levels
        df_importance['Nonzero Fraction'] = nonzero_levels
    
    # Prepare ranked lists
    ranked_lists = {}
    for neuron in encoded_neuron_names:
        ranked_list = df_importance[neuron].sort_values(ascending=False).reset_index()
        ranked_list.columns = ['Gene', 'Importance']
        if expr_level:
            ranked_list = ranked_list.merge(df_importance[['Expression Level', 'Nonzero Fraction']], left_on='Gene', right_index=True)
        ranked_lists[neuron] = ranked_list

    return ranked_lists

