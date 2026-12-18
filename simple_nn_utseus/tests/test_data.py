"""Tests for data loading."""
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from simple_nn_utseus.data import load_mnist_from_csv


class TestDataLoading:
    """Test data loading functions."""

    def test_load_mnist_from_csv(self):
        """Test MNIST CSV loading with synthetic data."""
        # Create temporary CSV files with synthetic data
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = os.path.join(tmpdir, "train.csv")
            test_path = os.path.join(tmpdir, "test.csv")

            # Create synthetic training data (100 samples, 784 features);
            # like the real MNIST CSV files, the first row is a header
            columns = ["label"] + [f"pixel{i}" for i in range(784)]
            train_data = np.random.randint(0, 255, (100, 785))
            train_data[:, 0] = np.random.randint(0, 10, 100)  # Labels
            pd.DataFrame(train_data, columns=columns).to_csv(
                train_path, index=False
            )

            # Create synthetic test data (20 samples)
            test_data = np.random.randint(0, 255, (20, 785))
            test_data[:, 0] = np.random.randint(0, 10, 20)  # Labels
            pd.DataFrame(test_data, columns=columns).to_csv(
                test_path, index=False
            )

            # Load data
            X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
                train_path, test_path, val_split=0.2
            )

            assert X_train.shape == (80, 784)
            assert y_train.shape == (80,)
            assert X_val.shape == (20, 784)
            assert y_val.shape == (20,)
            assert X_test.shape == (20, 784)
            assert y_test.shape == (20,)

            # Check data range (normalized to [0, 1])
            for X in (X_train, X_val, X_test):
                assert X.min() >= 0
                assert X.max() <= 1

            # Check label range
            assert y_train.min() >= 0
            assert y_train.max() <= 9

            # Train and validation sets together cover all 100 samples
            assert len(X_train) + len(X_val) == 100

    def test_invalid_val_split(self):
        """Test that an out-of-range val_split raises ValueError."""
        with pytest.raises(ValueError):
            load_mnist_from_csv("does_not_matter.csv", "does_not_matter.csv", val_split=1.0)