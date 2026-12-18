"""MNIST data loading utilities."""
from typing import Tuple

import numpy as np
import pandas as pd

from ._preprocessing import _create_validation_split, _normalize_images


def load_mnist_from_csv(
    train_csv_path: str,
    test_csv_path: str,
    val_split: float = 0.1,
) -> Tuple[
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
]:
    """Load MNIST from CSV files and split the training data into train/val.

    Each CSV file is expected to have a header row, with the label in
    the first column and 784 pixel values (0-255) in the remaining columns
    (the format of the course ``mnist_train.csv`` / ``mnist_test.csv``
    files). Pixel values are normalized to the [0, 1] range.

    Args:
        train_csv_path: Path to the training CSV file.
        test_csv_path: Path to the test CSV file.
        val_split: Fraction of the training data used for validation.

    Returns:
        Tuple ``(X_train, y_train, X_val, y_val, X_test, y_test)``.
    """
    if not 0.0 <= val_split < 1.0:
        raise ValueError("val_split must be in the range [0.0, 1.0)")

    train_data = pd.read_csv(train_csv_path)
    test_data = pd.read_csv(test_csv_path)

    y_train_full = train_data.iloc[:, 0].to_numpy(np.int64)
    X_train_full = _normalize_images(train_data.iloc[:, 1:].to_numpy(np.float32))

    y_test = test_data.iloc[:, 0].to_numpy(np.int64)
    X_test = _normalize_images(test_data.iloc[:, 1:].to_numpy(np.float32))

    X_train, y_train, X_val, y_val = _create_validation_split(
        X_train_full, y_train_full, val_split=val_split, seed=42
    )

    print(f"Training data shape: {X_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Validation data shape: {X_val.shape}")
    print(f"Validation labels shape: {y_val.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Test labels shape: {y_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test