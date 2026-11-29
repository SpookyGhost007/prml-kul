"""Digits 3-D training

Authors
-------
Vladislav Frolov <Vladislav.Frolov@student.lut.fi>

Purpose
-------

Train and evaluate a classifier on the 3-D digits dataset,
select the best learning rate and hidden-layer configuration using
k-fold cross-validation, save the trained model parameters, test the
model to tthe unseen test set and visualize the results.
"""

from pathlib import Path

import numpy as np

from classifier import Classifier
from evaluation import (
    accuracy,
    confusion_matrix,
    evaluate_configs,
    one_hot_encode,
    plot_config_results,
    plot_confusion_matrix,
    plot_test_accuracy,
    train_test_split,
)
from preprocessing import load_dataset

# Load, do the data exploration and preprocess dataset
X, labels, file = load_dataset("../digits_3d_training_data.zip")
print("X shape:", X.shape)
print("Labels shape:", labels.shape)
print("Classes:", np.unique(labels))

# Withold 20% of the data for testing
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.20, seed=42)
print("Training samples:", len(X_train))
print("Test samples:", len(X_test))

# LR - Choose the standard Learning Rates
# Hidden layer size - Try linear, the common single-layer, doubl-layer networks
# k - Not much data, can use larger k
learning_rates = [0.001, 0.01, 0.1]
hidden_sizes = [[], [16], [32], [64], [64, 32]]
k = 5

# Evaluate all combos of learning rates and network architectures
conf_results = evaluate_configs(
    X_train, y_train, lr=learning_rates, hidden_sizes=hidden_sizes, k=k, seed=42
)

# Rank the mean results
print("\n---------Ranked results---------\n")
for result in conf_results:
    print(
        f"LR={result['learning_rate']}, hidden={result['hidden_sizes']}, mean accuracy={result['mean_accuracy']:.3f}"
    )

best = conf_results[0]
best_learning_rate = best["learning_rate"]
best_hidden_sizes = best["hidden_sizes"]

print("Best configuration:")
print("Learning rate:", best_learning_rate)
print("Hidden sizes:", best_hidden_sizes)
print("Validation accuracy:", best["mean_accuracy"])


classes = np.unique(labels)
y_train_one_hot = one_hot_encode(y_train)

# Use of entire dataset to train the model
best_model = Classifier(
    hidden_sizes=best_hidden_sizes, learning_rate=best_learning_rate
)
best_model.fit(X_train, y_train_one_hot)

# Save the best performing model
best_model.save(Path("classifier_parameters.npz"))

# Test in on the test set
test_predictions_indices = best_model.predict(X_test)
test_predictions = classes[test_predictions_indices]
test_accuracy = accuracy(y_test, test_predictions)
print(f"Final test accuracy: {test_accuracy:.3f} ({test_accuracy * 100:.1f}%)")

cm = confusion_matrix(y_test, test_predictions)

# Plot the results
plot_config_results(conf_results)
plot_confusion_matrix(cm)
plot_test_accuracy(y_test, test_predictions)

Classifier(hidden_sizes=best_hidden_sizes, learning_rate=best_learning_rate).fit(
    X, one_hot_encode(labels)
).save(Path("classifier_parameters.npz"))
