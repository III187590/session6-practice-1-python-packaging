"""Internal metrics computation (not exposed to users)."""
import numpy as np


def _compute_accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    """Compute classification accuracy."""
    return float(np.mean(predictions == labels))


def _compute_confusion_matrix(
    predictions: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute a ``num_classes x num_classes`` confusion matrix."""
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, predicted_label in zip(labels, predictions):
        matrix[true_label, predicted_label] += 1
    return matrix