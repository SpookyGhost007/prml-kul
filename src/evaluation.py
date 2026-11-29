"""Digits 3-D evaluation

Authors
-------
Vladislav Frolov <Vladislav.Frolov@student.lut.fi>

Purpose
-------
Methods for splitting the data, one-hot encoding, cross-fold validation, 
accuracy calculation, selecting parameters with the best performance, and visualization.
"""

import matplotlib.pyplot as plt
import numpy as np

from classifier import Classifier


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train and test sets.

    Parameters
    ----------
    X : np.ndarray of shape (N, ...)
        Feature array
    y : np.ndarray of shape (N,)
        Class labels
    test_size : float, default=0.2
        Fraction of samples placed in the test set
    seed : int, default=42
        Seed for the random number generator
    """

    rng = np.random.default_rng(seed)
    train_indices, test_indices = [], []

    for label in np.unique(y):
        indices = np.where(y == label)[0]
        rng.shuffle(indices)
        n_test = max(1, int(round(len(indices) * test_size)))
        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def k_fold(
    y: np.ndarray,
    k: int = 3,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate stratified k-fold train and validation index splits.

    Parameters
    ----------
    y : np.ndarray of shape (N,)
        Class labels
    k : int, default=3
        Number of folds
    seed : int, default=42
        Seed for the random number generator
    """

    rng = np.random.default_rng(seed)
    folds = [[] for i in range(k)]

    for label in np.unique(y):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        parts = np.array_split(idx, k)
        for fold_id, part in enumerate(parts):
            folds[fold_id].extend(part.tolist())

    folds = [np.asarray(fold, dtype=int) for fold in folds]
    results = []
    all_idx = np.arange(len(y))

    for validation_idx in folds:
        train_idx = np.setdiff1d(all_idx, validation_idx)
        results.append((train_idx, validation_idx))
    return results


# Produce 0/1 vector for softmax
def one_hot_encode(
    y: np.ndarray,
) -> np.ndarray:
    """Convert labels into a one-hot encoded matrix.

    Parameters
    ----------
    y : np.ndarray of shape (N,)
        Class labels
    """

    classes = np.unique(y)
    class_to_indx = {label: i for i, label in enumerate(classes)}
    encoded = np.zeros((len(y), len(classes)), dtype=float)
    for row, label in enumerate(y):
        encoded[row, class_to_indx[label]] = 1.0
    return encoded


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred):
    classes = np.unique(y_true)

    cm = np.zeros((len(classes), len(classes)), dtype=int)

    for true_label, predicted_label in zip(y_true, y_pred):
        cm[true_label, predicted_label] += 1

    return cm


# Compare learning rates and hidden-layer sizes
def evaluate_configs(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: list[float],
    hidden_sizes: list[list[int] | tuple[int, ...] | int],
    k: int = 3,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Compare different learning rates and hidden-layers.

    Parameters
    ----------
    X_train : np.ndarray of shape (N, ...)
        Training feature array
    y_train : np.ndarray of shape (N,)
        Training class labels
    lr : list of float
        Learning rates
    hidden_sizes : list
        Hidden-layer configurations
    k : int, default=3
        Number of folds
    seed : int, default=42
        Seed for k-fold splitting
    """

    folds = k_fold(y_train, k=k, seed=seed)
    results = []

    for learning_rate in lr:
        for size in hidden_sizes:
            fold_scores = []
            for fold_number, (train_idx, val_idx) in enumerate(folds, start=1):
                model = Classifier(hidden_sizes=size, learning_rate=learning_rate)
                y_fold_train = one_hot_encode(y_train[train_idx])
                model.fit(X_train[train_idx], y_fold_train)
                predictions = model.predict(X_train[val_idx])
                score = accuracy(y_train[val_idx], predictions)
                fold_scores.append(score)
                print(
                    f"Fold {fold_number} (lr={learning_rate}, hidden={size}) -> accuracy: {score:.3f}"
                )

            results.append(
                {
                    "learning_rate": learning_rate,
                    "hidden_sizes": size,
                    "fold_accuracies": fold_scores,
                    "mean_accuracy": float(np.mean(fold_scores)),
                }
            )

    results.sort(key=lambda item: item["mean_accuracy"], reverse=True)
    return results


# Plot average validation accuracy for each tested configuration
def plot_config_results(
    results: list[dict[str, object]],
) -> None:
    """Plot and save a bar chart of mean validation accuracy for each configuration.

    Parameters
    ----------
    results : list of dict
        Dictionary of 'learning_rate', 'hidden_sizes', and 'mean_accuracy'
        sorted by accuracy mean.

    Returns
    -------
    None
        Saves the figure as 'config_results.png'.
    """

    labels = [f"LR={r['learning_rate']}, size={r['hidden_sizes']}" for r in results]
    means = [r["mean_accuracy"] for r in results]

    plt.figure(figsize=(10, 5))
    pos = np.arange(len(results))
    plt.bar(pos, means)
    plt.xticks(pos, labels, rotation=35, ha="right")
    plt.ylabel("Validation accuracy")
    plt.title("K-fold validation results")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("../figs/config_results.png")
    plt.close()


def plot_confusion_matrix(
    matrix: np.ndarray,
) -> None:
    """Plot the confusion matrix and save it.

    Parameters
    ----------
    matrix : np.ndarray of shape (10, 10)
        Confusion matrix for digits 0 through 9.

    Returns
    -------
    None
        Saves the figure as 'confusion_matrix_results.png'.
    """
    
    plt.figure(figsize=(7, 6))
    plt.imshow(matrix, interpolation="nearest")
    plt.title("Test confusion matrix")
    plt.colorbar()
    ticks = np.arange(10)  # Digits are always 0-9
    plt.xticks(ticks, ticks)
    plt.yticks(ticks, ticks)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            plt.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )

    plt.tight_layout()
    plt.savefig("../figs/confusion_matrix_results.png")
    plt.close()


# Correct vs incorrect test predictions
def plot_test_accuracy(
    y_test: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """Plot and save a bar chart of correct vs incorrect test predictions.

    Parameters
    ----------
    y_test : np.ndarray of shape (N,)
        True test labels
    y_pred : np.ndarray of shape (N,)
        Predicted test labels

    Returns
    -------
    None
        Saves the figure ass 'test_accuracy.png'.
    """

    correct = int(np.sum(y_test == y_pred))
    incorrect = len(y_test) - correct
    plt.figure(figsize=(5, 4))
    plt.bar(["Correct", "Incorrect"], [correct, incorrect])
    plt.ylabel("Number of samples")
    plt.title("Final test predictions")
    plt.tight_layout()
    plt.savefig("../figs/test_accuracy.png")
    plt.close()
