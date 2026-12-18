"""General utility functions."""
from typing import Sequence

import numpy as np


def set_random_seed(seed: int = 42) -> None:
    """Set the NumPy random seed for reproducibility.

    Args:
        seed: Random seed value.
    """
    np.random.seed(seed)


def print_network_architecture(network: Sequence) -> None:
    """Print a readable summary of the network architecture.

    Args:
        network: Sequence of layer objects.
    """
    print("Network Architecture:")
    print("-" * 50)
    for i, layer in enumerate(network):
        layer_type = layer.__class__.__name__
        if hasattr(layer, "weights"):
            shape = f"{layer.weights.shape[0]} -> {layer.weights.shape[1]}"
            print(f"Layer {i}: {layer_type:15} ({shape})")
        else:
            print(f"Layer {i}: {layer_type:15}")
    print("-" * 50)