"""Tests for loss functions and package-level exports."""
import numpy as np

from simple_nn_utseus import (
    Dense,
    Layer,
    ReLU,
    Sigmoid,
    forward,
    load_mnist_from_csv,
    predict,
    print_network_architecture,
    set_random_seed,
    softmax,
    softmax_crossentropy_with_logits,
    train,
    train_network,
)
from simple_nn_utseus.losses import softmax as losses_softmax


class TestSoftmax:
    """Test softmax and softmax cross-entropy."""

    def test_softmax_sums_to_one(self):
        rng = np.random.RandomState(0)
        logits = rng.randn(5, 4)
        probs = softmax(logits)
        assert probs.shape == logits.shape
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(5), rtol=1e-6)
        assert np.all(probs > 0)

    def test_softmax_numerically_stable(self):
        probs = softmax(np.array([[1000.0, 1000.0, 1000.0]]))
        assert np.all(np.isfinite(probs))
        np.testing.assert_allclose(probs, np.full((1, 3), 1.0 / 3.0), rtol=1e-6)

    def test_crossentropy_loss_and_gradient(self):
        logits = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
        labels = np.array([0, 2])
        loss, grad = softmax_crossentropy_with_logits(logits, labels)

        # Loss must be positive and gradient must have the same shape as logits
        assert loss > 0
        assert grad.shape == logits.shape

        # Gradient rows sum to zero because softmax probabilities sum to one
        np.testing.assert_allclose(grad.sum(axis=1), np.zeros(2), atol=1e-12)

        # Gradient equals (softmax(logits) - one_hot) / batch_size
        one_hot = np.eye(3)[labels]
        expected = (softmax(logits) - one_hot) / 2
        np.testing.assert_allclose(grad, expected)


class TestPackageExports:
    """Test that the public API is exported as documented."""

    def test_public_objects_are_accessible(self):
        for obj in (
            load_mnist_from_csv, Layer, Dense, ReLU, Sigmoid,
            softmax_crossentropy_with_logits, softmax,
            forward, predict, train, train_network,
            set_random_seed, print_network_architecture,
        ):
            assert obj is not None

    def test_layers_all(self):
        import simple_nn_utseus.layers as layers
        assert set(layers.__all__) == {"Layer", "Dense", "ReLU", "Sigmoid"}

    def test_data_all(self):
        import simple_nn_utseus.data as data
        assert data.__all__ == ["load_mnist_from_csv"]

    def test_re_exports_match(self):
        assert softmax is losses_softmax