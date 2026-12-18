"""Internal preprocessing utilities (not exposed to users)."""
from typing import Tuple

import numpy as np


def _normalize_images(images: np.ndarray) -> np.ndarray:
    """Normalize uint8 pixel values (0-255) to float32 in [0, 1]."""
    return images.astype(np.float32) / 255.0


def _create_validation_split(
    X: np.ndarray,
    y: np.ndarray,
    val_split: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Randomly hold out ``val_split`` of the data as a validation set.

    A local ``RandomState`` is used so that shuffling does not disturb the
    global NumPy random state (and therefore experiment reproducibility).

    Returns:
        Tuple ``(X_train, y_train, X_val, y_val)``.
    """
    n_samples = len(X)
    # ``round`` avoids floating-point surprises such as int(100 * 0.2) == 19
    n_val = min(max(int(round(n_samples * val_split)), 0), n_samples)

    rng = np.random.RandomState(seed)
    val_indices = rng.choice(n_samples, n_val, replace=False)

    train_mask = np.ones(n_samples, dtype=bool)
    train_mask[val_indices] = False

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_indices], y[val_indices]
    return X_train, y_train, X_val, y_val