# simple_nn_utseus

A small, educational neural network library implemented from scratch with NumPy.
It was built for the **Session 6 – Python packaging** practice of the Data
Engineering Master 2026 Fall course at UTSEUS.

The package turns the single-file script `code-my_nn.py` into a modular,
installable Python package with a clean public API, tests, documentation and
modern `pyproject.toml` configuration.

## Features

- Fully connected (`Dense`) and activation (`ReLU`, `Sigmoid`) layers
- Numerically stable `softmax` and `softmax_crossentropy_with_logits`
- Forward pass, prediction, backpropagation and full-batch gradient descent
- MNIST CSV loader with automatic train/validation split and normalization
- Utility helpers for reproducibility and architecture summaries
- Type hints (`py.typed`) and a pytest test suite

## Project structure

```text
practice-1-with-python-packaging/
├── simple_nn_utseus/              # Main package directory
│   ├── __init__.py                # Package-level API (exports public interface)
│   ├── py.typed                   # PEP 561 type hints marker
│   ├── data/                      # Data loading subpackage
│   │   ├── __init__.py            # Exports data utilities
│   │   ├── mnist_loader.py        # MNIST data loading
│   │   └── _preprocessing.py      # Internal preprocessing (not exported)
│   ├── layers/                    # Neural network layers subpackage
│   │   ├── __init__.py            # Exports layer classes
│   │   ├── base.py                # Base Layer class
│   │   ├── dense.py               # Dense layer
│   │   ├── activation.py          # ReLU and Sigmoid activations
│   │   └── _utils.py              # Internal initialization utilities
│   ├── losses/                    # Loss functions subpackage
│   │   ├── __init__.py            # Exports loss functions
│   │   └── crossentropy.py        # Softmax cross-entropy implementation
│   ├── training/                  # Training utilities subpackage
│   │   ├── __init__.py            # Exports training functions
│   │   ├── trainer.py             # Training loop
│   │   └── _metrics.py            # Internal metrics (not exported)
│   └── utils/                     # General utilities
│       ├── __init__.py
│       └── helpers.py             # Helper functions
├── tests/                         # Test directory
│   ├── __init__.py
│   ├── test_layers.py
│   ├── test_training.py
│   ├── test_data.py
│   └── test_losses.py
├── verify_installation.py         # Installation check script
├── import-examples.py             # Import styles demonstration
├── train_mnist_example.py         # Complete MNIST training example
├── mnist_train.csv                # Training data
├── mnist_test.csv                 # Test data
├── README.md                      # Package documentation
├── LICENSE                        # MIT license
├── pyproject.toml                 # Modern packaging configuration
└── .gitignore
```

## Installation

Requires Python 3.8 or newer.

Run the following commands from the `practice-1-with-python-packaging` folder:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

### Editable install (for development)

```bash
python -m pip install -e .
```

Editable mode (`-e`) links the installed package to the source directory so
changes to the code take effect immediately without reinstalling. It requires
pip 21.3 or newer (upgrade pip first if you get an editable-mode error).

### Install development dependencies

```bash
python -m pip install -e ".[dev]"
```

### Verify the installation

```bash
python verify_installation.py
python import-examples.py
```

Expected output of `verify_installation.py`:

```text
0.1.0
Successfully imported!
```

You can also import directly in an interactive Python session:

```python
from simple_nn_utseus import Dense, ReLU
from simple_nn_utseus.layers.activation import ReLU
```

## Quick start

```python
from simple_nn_utseus import (
    Dense,
    ReLU,
    load_mnist_from_csv,
    print_network_architecture,
    set_random_seed,
    train_network,
)

set_random_seed(42)
X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
    "mnist_train.csv", "mnist_test.csv", val_split=0.1
)

network = [
    Dense(784, 128, learning_rate=0.1),
    ReLU(),
    Dense(128, 64, learning_rate=0.1),
    ReLU(),
    Dense(64, 10, learning_rate=0.1),
]

print_network_architecture(network)
history = train_network(
    network, X_train, y_train, X_val, y_val, num_epochs=50
)
```

To run the complete example (including test-set evaluation):

```bash
python train_mnist_example.py
```

The example searches the current working directory, its own directory and
parent directories for `mnist_train.csv` / `mnist_test.csv`, so it works from
the `practice-1-with-python-packaging` folder.

## Public API

All commonly used objects can be imported directly from the top-level package:

| Name | Description |
| --- | --- |
| `load_mnist_from_csv` | Load MNIST CSVs, normalize pixels and split train/validation |
| `Layer` | Base layer class (identity forward/backward) |
| `Dense` | Fully connected layer with He initialization |
| `ReLU` | ReLU activation layer |
| `Sigmoid` | Sigmoid activation layer |
| `softmax` | Numerically stable softmax |
| `softmax_crossentropy_with_logits` | Loss value and gradient w.r.t. logits |
| `forward` | Run a forward pass through a list of layers |
| `predict` | Return predicted class labels |
| `train` | One full-batch gradient descent step; returns the loss |
| `train_network` | Full training loop; returns per-epoch history |
| `set_random_seed` | Seed NumPy for reproducible experiments |
| `print_network_architecture` | Pretty-print a network summary |

### Import hierarchy

```python
# 1. Top-level package (recommended for users)
from simple_nn_utseus import Dense, ReLU, load_mnist_from_csv

# 2. Subpackage
from simple_nn_utseus.layers import Dense, ReLU
from simple_nn_utseus.data import load_mnist_from_csv

# 3. Specific module
from simple_nn_utseus.layers.dense import Dense
from simple_nn_utseus.layers.activation import ReLU

# 4. Entire subpackage
import simple_nn_utseus.layers as layers
network = [layers.Dense(784, 64), layers.ReLU()]

# 5. Private modules (internal, not listed in __all__)
from simple_nn_utseus.layers import _utils            # not intended for users
from simple_nn_utseus.data import _preprocessing      # not exported
```

Public names are listed in each subpackage's `__all__`. Internal helpers start
with an underscore (`_utils.py`, `_metrics.py`, `_preprocessing.py`).

## Testing

```bash
pytest                      # run all tests
pytest -v                   # verbose output
pytest --cov=simple_nn_utseus --cov-report=term-missing
```

Tests cover layer forward/backward behavior, loss values and gradients,
training loss decrease, the training loop history, CSV loading and the public
export surface.

## Building a distribution

```bash
pip install -e ".[build]"
python -m build
```

This produces a source distribution and a wheel in `dist/`:

- `simple_nn_utseus-0.1.0.tar.gz`
- `simple_nn_utseus-0.1.0-py3-none-any.whl`

The package can be uploaded to TestPyPI first for practice:

```bash
python -m twine upload --repository testpypi dist/*
```

This educational package is **not** published to the real PyPI: PyPI is meant
for production-ready, maintained packages, and publishing practice packages
would pollute the package namespace. Local editable installation or a private
repository is the right choice here.

## License

This project is licensed under the MIT License – see [LICENSE](LICENSE).

## Author

张家好