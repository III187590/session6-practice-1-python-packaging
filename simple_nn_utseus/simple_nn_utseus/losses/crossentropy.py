"""Cross-entropy loss implementations."""
from typing import Tuple

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute softmax probabilities in a numerically stable way.

    Args:
        logits: Raw scores, shape ``(batch_size, num_classes)``.

    Returns:
        Probability distribution over classes (rows sum to 1).
    """
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def softmax_crossentropy_with_logits(
    logits: np.ndarray,
    labels: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Compute softmax cross-entropy loss and its gradient w.r.t. logits.

    Args:
        logits: Raw network outputs (before softmax),
            shape ``(batch_size, num_classes)``.
        labels: True class labels as integers, shape ``(batch_size,)``.

    Returns:
        Tuple ``(loss, gradient)``:
            - loss: Scalar loss value averaged over the batch.
            - gradient: Gradient of the loss w.r.t. logits,
              same shape as ``logits``.
    """
    batch_size = logits.shape[0]

    # Create one-hot encoded labels
    one_hot_labels = np.zeros_like(logits)
    one_hot_labels[np.arange(batch_size), labels] = 1.0

    # Compute softmax and cross-entropy loss
    softmax_probs = softmax(logits)
    loss = -np.sum(one_hot_labels * np.log(softmax_probs + 1e-9)) / batch_size

    # Gradient of cross-entropy with respect to logits
    grad = (softmax_probs - one_hot_labels) / batch_size

    return float(loss), grad