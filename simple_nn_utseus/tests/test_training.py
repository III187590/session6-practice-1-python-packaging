"""Tests for training utilities."""
import numpy as np

from simple_nn_utseus.layers import Dense, ReLU
from simple_nn_utseus.training import forward, predict, train, train_network


class TestTraining:
    """Test training utilities."""

    def test_forward_pass(self):
        """Test forward pass through network."""
        network = [Dense(10, 5), ReLU(), Dense(5, 3)]
        x = np.random.randn(32, 10)
        activations = forward(network, x)

        # Should have one activation per layer
        assert len(activations) == 3
        # Final output should have the correct shape
        assert activations[-1].shape == (32, 3)

    def test_predict(self):
        """Test prediction function."""
        network = [Dense(10, 5), ReLU(), Dense(5, 3)]
        x = np.random.randn(32, 10)
        predictions = predict(network, x)

        # Should return class indices
        assert predictions.shape == (32,)
        assert predictions.dtype in [np.int32, np.int64]
        # All predictions should be valid class indices (0, 1, or 2)
        assert all(0 <= p < 3 for p in predictions)

    def test_train_reduces_loss(self):
        """Test that training reduces loss over time."""
        np.random.seed(42)
        network = [Dense(10, 10, learning_rate=0.1)]

        # Simple problem: learn an identity-like mapping
        X = np.eye(10)
        y = np.arange(10)

        losses = [train(network, X, y) for _ in range(100)]

        assert losses[-1] < losses[0], "Loss should decrease during training"

    def test_train_updates_all_parameters(self):
        """Test that train performs backpropagation through all layers."""
        np.random.seed(0)
        network = [Dense(6, 4), ReLU(), Dense(4, 3)]
        x = np.random.randn(8, 6)
        y = np.random.randint(0, 3, size=8)

        weights_before = [layer.weights.copy() for layer in network if hasattr(layer, "weights")]
        loss = train(network, x, y)
        weights_after = [layer.weights for layer in network if hasattr(layer, "weights")]

        assert np.isfinite(loss)
        for before, after in zip(weights_before, weights_after):
            assert not np.allclose(before, after)

    def test_train_network_history(self):
        """Test that train_network returns per-epoch history of the right length."""
        np.random.seed(0)
        network = [Dense(6, 4), ReLU(), Dense(4, 3)]
        X_train = np.random.randn(20, 6)
        y_train = np.random.randint(0, 3, size=20)
        X_val = np.random.randn(5, 6)
        y_val = np.random.randint(0, 3, size=5)

        history = train_network(
            network, X_train, y_train, X_val, y_val, num_epochs=3
        )

        assert set(history) == {"loss", "train_accuracy", "val_accuracy"}
        for values in history.values():
            assert len(values) == 3
        assert all(0.0 <= acc <= 1.0 for acc in history["train_accuracy"])
        assert all(0.0 <= acc <= 1.0 for acc in history["val_accuracy"])