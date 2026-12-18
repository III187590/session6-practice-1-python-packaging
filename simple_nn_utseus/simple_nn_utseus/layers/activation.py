"""Activation function layers."""
import numpy as np

from .base import Layer


class ReLU(Layer):
    """Rectified Linear Unit activation function."""

    def forward(self, input: np.ndarray) -> np.ndarray:
        """Apply ReLU: max(0, x)."""
        self.input = input
        return np.maximum(0, input)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Compute gradient: 1 if x > 0, else 0.

        Args:
            grad_output: Gradient from the next layer.

        Returns:
            Gradient multiplied by the ReLU derivative.
        """
        relu_grad = self.input > 0
        return grad_output * relu_grad


class Sigmoid(Layer):
    """Sigmoid activation function."""

    def forward(self, input: np.ndarray) -> np.ndarray:
        """Apply sigmoid: 1 / (1 + exp(-x))."""
        # Clip the exponent to avoid overflow for very negative inputs
        clipped = np.clip(input, -500.0, 500.0)
        self.output = 1.0 / (1.0 + np.exp(-clipped))
        return self.output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Compute gradient: sigmoid(x) * (1 - sigmoid(x))."""
        return grad_output * self.output * (1.0 - self.output)