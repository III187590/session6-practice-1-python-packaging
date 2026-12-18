"""Training utilities for neural networks."""
from typing import Dict, List, Sequence

import numpy as np

from ..losses.crossentropy import softmax, softmax_crossentropy_with_logits
from ._metrics import _compute_accuracy


def forward(network: Sequence, X: np.ndarray) -> List[np.ndarray]:
    """Perform a forward pass through the network.

    Args:
        network: Sequence of layer objects.
        X: Input data.

    Returns:
        List of activations from each layer.
    """
    activations = []
    input_data = X

    for layer in network:
        input_data = layer.forward(input_data)
        activations.append(input_data)

    return activations


def predict(network: Sequence, X: np.ndarray) -> np.ndarray:
    """Get predicted class labels from the network.

    Args:
        network: Sequence of layer objects.
        X: Input data.

    Returns:
        Predicted class labels, shape ``(batch_size,)``.
    """
    logits = forward(network, X)[-1]
    probs = softmax(logits)
    return np.argmax(probs, axis=-1)


def train(network: Sequence, X: np.ndarray, y: np.ndarray) -> float:
    """Train the network on a batch of data (one gradient-descent step).

    Args:
        network: Sequence of layer objects.
        X: Input data.
        y: True labels.

    Returns:
        Loss value for this batch.
    """
    # Forward pass
    activations = forward(network, X)
    logits = activations[-1]

    # Compute loss and initial gradient w.r.t. logits
    loss, grad_logits = softmax_crossentropy_with_logits(logits, y)

    # Backward pass (backpropagation); each Dense layer updates its weights
    grad_output = grad_logits
    for layer in reversed(network):
        grad_output = layer.backward(grad_output)

    return loss


def train_network(
    network: Sequence,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_epochs: int = 200,
) -> Dict[str, List[float]]:
    """Full mini-batch-free (full batch) gradient descent training loop.

    Args:
        network: Sequence of layer objects.
        X_train: Training data.
        y_train: Training labels.
        X_val: Validation data.
        y_val: Validation labels.
        num_epochs: Number of training epochs.

    Returns:
        Training history with keys ``"loss"``, ``"train_accuracy"`` and
        ``"val_accuracy"``, each mapping to a list with one value per epoch.
    """
    history: Dict[str, List[float]] = {
        "loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }

    print(f"Training on {len(X_train)} examples using Gradient Descent")

    for epoch in range(num_epochs):
        # Train on the entire dataset (full batch gradient descent)
        loss = train(network, X_train, y_train)

        # Compute training accuracy
        train_accuracy = _compute_accuracy(predict(network, X_train), y_train)

        # Compute validation accuracy
        val_accuracy = _compute_accuracy(predict(network, X_val), y_val)

        history["loss"].append(loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch {epoch + 1}/{num_epochs} - "
            f"Loss: {loss:.4f}, "
            f"Train Accuracy: {train_accuracy:.4f}, "
            f"Validation Accuracy: {val_accuracy:.4f}"
        )

    return history