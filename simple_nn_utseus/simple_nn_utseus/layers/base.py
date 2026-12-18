"""Base layer class for neural network layers."""
import numpy as np


class Layer:
    """Base class for all neural network layers."""

    def forward(self, input: np.ndarray) -> np.ndarray:
        """Forward pass.

        Args:
            input: Input data.

        Returns:
            Output of the layer (identity by default).
        """
        return input

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass.

        Args:
            grad_output: Gradient of the loss with respect to the layer output.

        Returns:
            Gradient of the loss with respect to the layer input
            (identity by default).
        """
        return grad_output