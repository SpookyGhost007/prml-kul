"""Digits 3-D evaluation

Authors
-------
Vladislav Frolov <Vladislav.Frolov@student.lut.fi>
"""

import matplotlib.pyplot as plt
import numpy as np

from classifier import Classifier


# Train/test split
def train_test_split(X, y, test_size=0.2, seed=42):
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


def k_fold(y, k=3, seed=42):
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
def one_hot_encode(y):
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
def evaluate_configs(X_train, y_train, lr, hidden_sizes, k=3, seed=42):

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
def plot_config_results(results):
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


def plot_confusion_matrix(matrix):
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
def plot_test_accuracy(y_test, y_pred):
    correct = int(np.sum(y_test == y_pred))
    incorrect = len(y_test) - correct
    plt.figure(figsize=(5, 4))
    plt.bar(["Correct", "Incorrect"], [correct, incorrect])
    plt.ylabel("Number of samples")
    plt.title("Final test predictions")
    plt.tight_layout()
    plt.savefig("../figs/test_accuracy.png")
    plt.close()
