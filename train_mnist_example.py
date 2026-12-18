"""
Example: Training a neural network on the MNIST dataset.

This script demonstrates how to use the simple_nn_utseus package to build and
train a neural network on the MNIST dataset. It also prints the final test
accuracy on the held-out test set.

Run from the practice-1-with-python-packaging folder (after installing the
package with ``pip install -e .`` or directly, since the package directory is
in the working directory):

    python train_mnist_example.py
"""

from pathlib import Path

from simple_nn_utseus import (
    Dense,
    ReLU,
    load_mnist_from_csv,
    predict,
    print_network_architecture,
    set_random_seed,
    train_network,
)


def _find_mnist_files():
    """Locate mnist_train.csv and mnist_test.csv near the current directory.

    Searches the current working directory, the examples directory, its parent
    (package root) and the parent of the package root, because the CSV files
    may be stored either alongside the package or in the course practice
    folder.
    """
    script_dir = Path(__file__).resolve().parent
    candidate_dirs = [
        Path.cwd(),
        script_dir,
        script_dir.parent,
        script_dir.parent.parent,
    ]
    for directory in candidate_dirs:
        train_path = directory / "mnist_train.csv"
        test_path = directory / "mnist_test.csv"
        if train_path.is_file() and test_path.is_file():
            return str(train_path), str(test_path)
    searched = ", ".join(str(d) for d in candidate_dirs)
    raise FileNotFoundError(
        "Could not find mnist_train.csv and mnist_test.csv. "
        f"Searched: {searched}"
    )


def main():
    """Main training function."""
    # Set random seed for reproducibility
    set_random_seed(42)

    # Load MNIST data
    print("Loading MNIST data...")
    train_csv, test_csv = _find_mnist_files()
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
        train_csv, test_csv, val_split=0.1
    )

    # Build network architecture
    network = [
        Dense(784, 128, learning_rate=0.1),  # Input: 784 (28x28 images)
        ReLU(),
        Dense(128, 64, learning_rate=0.1),
        ReLU(),
        Dense(64, 10, learning_rate=0.1),    # Output: 10 classes (0-9)
    ]

    # Print network structure
    print_network_architecture(network)

    # Train the network
    print("\nStarting training...")
    train_network(
        network=network,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        num_epochs=50,
    )

    # Evaluate on the test set
    test_accuracy = float((predict(network, X_test) == y_test).mean())
    print(f"\nTest accuracy: {test_accuracy:.4f}")
    print("Training complete!")


if __name__ == "__main__":
    main()