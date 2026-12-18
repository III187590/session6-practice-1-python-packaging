"""Internal layer utilities (not exposed to users)."""
import numpy as np


def _he_initialization(input_size: int, output_size: int) -> np.ndarray:
    """He initialization for weights used before ReLU activations.

    Variance is ``2 / input_size``, which keeps activation variance stable
    across layers when ReLU zeroes out about half of its inputs.
    """
    return np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)


def _xavier_initialization(input_size: int, output_size: int) -> np.ndarray:
    """Xavier/Glorot initialization for weights used before tanh/sigmoid."""
    return np.random.randn(input_size, output_size) * np.sqrt(1.0 / input_size)