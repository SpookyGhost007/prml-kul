"""Multilayer perceptron classifier implemented from scratch in NumPy.

Authors
-------
Matěj Neděla <Matej.Nedela@student.lut.fi>

Notes
-----
Values:
    W     ... Layer weight matrix
    b     ... Layer bias values
    z     ... Layer pre-activation values
    h     ... Layer activation values
    p     ... Output layer class probabilities
    ln p  ... Output layer class log-probabilities
    y     ... Output layer one-hot target values
    C     ... Mean cross entropy loss value

Dimensions:
    N     ... Number of samples in the batch
    d     ... Number of neurons in the layer
    d_in  ... Number of neurons in the previous layer (or input layer)
    d_out ... Number of neurons in the current layer (or output layer)

Indices:
    i     ... Sample index (dimension N)
    j     ... Current layer neuron index (dimension d or d_out)
    k     ... Previous layer neuron index (dimension d_in)
    l     ... Current layer summation index (dimension d or d_out)
    c     ... Target class index (dimension d_out)
"""

from itertools import pairwise
from pathlib import Path
from typing import Any, Self

import numpy as np


def softmax(
    z: np.ndarray,
) -> np.ndarray:
    """Compute the softmax probabilities.

    Parameters
    ----------
    z : np.ndarray of shape (N, d_out)
        Output layer pre-activation values

    Returns
    -------
    np.ndarray of shape (N, d_out)
        Output layer class probabilities p

    Notes
    -----
    p_ij = exp(z_ij - m_i) / Σ_l exp(z_il - m_i), where:
        m_i ... arbitrary shift for numerical stability
    """

    z = z - np.max(z, axis=1, keepdims=True)

    return np.exp(z) / np.sum(np.exp(z), axis=1, keepdims=True)


def log_softmax(
    z: np.ndarray,
) -> np.ndarray:
    """Compute the softmax log-probabilities.

    Parameters
    ----------
    z : np.ndarray of shape (N, d_out)
        Output layer pre-activation values

    Returns
    -------
    np.ndarray of shape (N, d_out)
        Output layer class log-probabilities ln p

    Notes
    -----
    ln p_ij = (z_ij - m_i) - ln Σ_l exp(z_il - m_i), where:
        m_i ... arbitrary shift for numerical stability
    """

    z = z - np.max(z, axis=1, keepdims=True)

    return z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))


def rectified_linear_unit(
    z: np.ndarray,
) -> np.ndarray:
    """Compute the rectified linear unit activation values.

    Parameters
    ----------
    z : np.ndarray of shape (N, d)
        Hidden layer pre-activation values

    Returns
    -------
    np.ndarray of shape (N, d)
        Hidden layer activation values h

    Notes
    -----
    h_ij = max(0, z_ij)
    """

    return np.maximum(0, z)


def rectified_linear_unit_grad(
    nabla_h: np.ndarray,
    h: np.ndarray,
) -> np.ndarray:
    """Compute the rectified linear unit pre-activation gradients.

    Parameters
    ----------
    nabla_h : np.ndarray of shape (N, d)
        Hidden layer activation gradients
    h : np.ndarray of shape (N, d)
        Hidden layer activation values

    Returns
    -------
    np.ndarray of shape (N, d)
        Hidden layer pre-activation gradients ∇z

    Notes
    -----
    ∇z_ij = ∇h_ij [h_ij > 0]
    """

    return nabla_h * (h > 0)


def softmax_cross_entropy(
    z: np.ndarray,
    y: np.ndarray,
) -> float:
    """Compute the softmax cross entropy loss value.

    Parameters
    ----------
    z : np.ndarray of shape (N, d_out)
        Output layer pre-activation values
    y : np.ndarray of shape (N, d_out)
        Output layer one-hot target values

    Returns
    -------
    float
        Mean cross entropy loss value C

    Notes
    -----
    C = -1/N Σ_i Σ_j ln p_ij y_ij, where:
        ln p_ij = log_softmax(z)_ij
    """

    N = y.shape[0]
    log_p = log_softmax(z)

    return -1 / N * np.sum(log_p * y)


def softmax_cross_entropy_grad(
    z: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Compute the softmax cross entropy pre-activation gradients.

    Parameters
    ----------
    z : np.ndarray of shape (N, d_out)
        Output layer pre-activation values
    y : np.ndarray of shape (N, d_out)
        Output layer one-hot target values

    Returns
    -------
    np.ndarray of shape (N, d_out)
        Output layer pre-activation gradients ∇z

    Notes
    -----
    ∇z_ij = 1/N (p_ij - y_ij), where:
        p_ij = softmax(z)_ij

    Derivation:
        C = 1/N Σ_i C_i
        C_i = -ln(exp(z_ic) / Σ_l exp(z_il)) = ln Σ_l exp(z_il) - z_ic
        ∂C_i/∂z_ij = exp(z_ij) / Σ_l exp(z_il) - 1 = p_ij - 1 ... when j = c
        ∂C_i/∂z_ij = exp(z_ij) / Σ_l exp(z_il)     = p_ij     ... when j ≠ c
        ∂C_i/∂z_ij = p_ij - y_ij
        ∂C/∂z_ij = 1/N (p_ij - y_ij)
    """

    N = y.shape[0]
    p = softmax(z)

    return 1 / N * (p - y)


def forward_step(
    h: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Compute the linear layer pre-activation values.

    Parameters
    ----------
    h : np.ndarray of shape (N, d_in)
        Previous layer activation values
    W : np.ndarray of shape (d_in, d_out)
        Current layer weight matrix
    b : np.ndarray of shape (d_out,)
        Current layer bias values

    Returns
    -------
    np.ndarray of shape (N, d_out)
        Current layer pre-activation values z

    Notes
    -----
    z_ij = Σ_k h_ik W_kj + b_j
    """

    z = h @ W + b

    return z


def backward_step(
    nabla_z: np.ndarray,
    h: np.ndarray,
    W: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the linear layer gradients.

    Parameters
    ----------
    nabla_z : np.ndarray of shape (N, d_out)
        Current layer pre-activation gradients
    h : np.ndarray of shape (N, d_in)
        Previous layer activation values
    W : np.ndarray of shape (d_in, d_out)
        Current layer weight matrix

    Returns
    -------
    np.ndarray of shape (N, d_in)
        Previous layer activation gradients ∇h
    np.ndarray of shape (d_in, d_out)
        Current layer weight gradients ∇W
    np.ndarray of shape (d_out,)
        Current layer bias gradients ∇b

    Notes
    -----
    ∇h_ik = Σ_j ∇z_ij W_kj
    ∇W_kj = Σ_i h_ik ∇z_ij
    ∇b_j = Σ_i ∇z_ij
    """

    nabla_h = nabla_z @ W.T
    nabla_W = h.T @ nabla_z
    nabla_b = np.sum(nabla_z, axis=0)

    return nabla_h, nabla_W, nabla_b


def forward_propagation(
    x: np.ndarray,
    Ws: list[np.ndarray],
    bs: list[np.ndarray],
) -> tuple[list[np.ndarray], np.ndarray]:
    """Perform the forward propagation through the network.

    Parameters
    ----------
    x : np.ndarray of shape (N, d_in)
        Input layer activation values
    Ws : list of np.ndarray of shapes (d_in, d_out)
        List of layer weight matrices
    bs : list of np.ndarray of shapes (d_out,)
        List of layer bias values

    Returns
    -------
    list of np.ndarray of shapes (N, d)
        List of layer activation values (including input, excluding output layer) h
    np.ndarray of shape (N, d_out)
        Output layer pre-activation values z
    """

    hs = [x]

    for W, b in zip(Ws[:-1], bs[:-1]):
        z = forward_step(hs[-1], W, b)
        h = rectified_linear_unit(z)

        hs.append(h)

    z = forward_step(hs[-1], Ws[-1], bs[-1])

    return hs, z


def backward_propagation(
    nabla_z: np.ndarray,
    hs: list[np.ndarray],
    Ws: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Perform the backward propagation through the network.

    Parameters
    ----------
    nabla_z : np.ndarray of shape (N, d_out)
        Output layer pre-activation gradients
    hs : list of np.ndarray of shapes (N, d)
        List of layer activation values (including input, excluding output layer)
    Ws : list of np.ndarray of shapes (d_in, d_out)
        List of layer weight matrices

    Returns
    -------
    list of np.ndarray of shapes (d_in, d_out)
        List of layer weight gradients ∇W
    list of np.ndarray of shapes (d_out,)
        List of layer bias gradients ∇b
    """

    nabla_h, nabla_W, nabla_b = backward_step(nabla_z, hs[-1], Ws[-1])

    nabla_Ws = [nabla_W]
    nabla_bs = [nabla_b]

    for h_curr, h_prev, W in reversed(list(zip(hs[1:], hs[:-1], Ws[:-1]))):
        nabla_z = rectified_linear_unit_grad(nabla_h, h_curr)

        nabla_h, nabla_W, nabla_b = backward_step(nabla_z, h_prev, W)

        nabla_Ws.append(nabla_W)
        nabla_bs.append(nabla_b)

    return nabla_Ws[::-1], nabla_bs[::-1]


class Classifier:
    """Multilayer perceptron classifier with ReLU, softmax and cross entropy.

    Parameters
    ----------
    hidden_sizes : list of int
        List of hidden layer neuron counts
    learning_rate : float
        Gradient descent step size
    stop_tolerance : float, default=1e-6
        Minimum loss change between training epochs
    max_epochs : int, default=15_000
        Maximum number of training epochs
    seed : int, default=42
        Weight initialization random seed

    Attributes
    ----------
    Ws : list of np.ndarray of shapes (d_in, d_out)
        List of layer weight matrices
    bs : list of np.ndarray of shapes (d_out,)
        List of layer bias values
    Cs : list of float
        List of mean cross entropy loss values
    """

    hidden_sizes: list[int]
    learning_rate: float
    stop_tolerance: float
    max_epochs: int
    seed: int

    Ws: list[np.ndarray]
    bs: list[np.ndarray]
    Cs: list[float]

    def __init__(
        self,
        hidden_sizes: list[int],
        learning_rate: float,
        stop_tolerance: float = 1e-6,
        max_epochs: int = 15_000,
        seed: int = 42,
    ):
        self.hidden_sizes = hidden_sizes
        self.learning_rate = learning_rate
        self.stop_tolerance = stop_tolerance
        self.max_epochs = max_epochs
        self.seed = seed

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> Self:
        """Train the classifier.

        Parameters
        ----------
        x : np.ndarray of shape (N, d_in)
            Input layer activation values
        y : np.ndarray of shape (N, d_out)
            Output layer one-hot target values

        Returns
        -------
        Classifier
            Trained classifier

        Notes
        -----
        W = W - learning_rate ∇W
        b = b - learning_rate ∇b
        """

        rng = np.random.default_rng(self.seed)

        self.Ws = []
        self.bs = []
        self.Cs = []

        for d_in, d_out in pairwise([x.shape[1], *self.hidden_sizes, y.shape[1]]):
            W = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_out))
            b = np.zeros(d_out)

            self.Ws.append(W)
            self.bs.append(b)

        C_prev = np.inf

        for _ in range(self.max_epochs):
            hs, z = forward_propagation(x, self.Ws, self.bs)

            C = softmax_cross_entropy(z, y)
            nabla_z = softmax_cross_entropy_grad(z, y)

            nabla_Ws, nabla_bs = backward_propagation(nabla_z, hs, self.Ws)

            for W, nabla_W in zip(self.Ws, nabla_Ws):
                W -= self.learning_rate * nabla_W

            for b, nabla_b in zip(self.bs, nabla_bs):
                b -= self.learning_rate * nabla_b

            self.Cs.append(C)

            if abs(C_prev - C) < self.stop_tolerance:
                break

            C_prev = C

        return self

    def predict_proba(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """Predict the class probabilities.

        Parameters
        ----------
        x : np.ndarray of shape (N, d_in)
            Input layer activation values

        Returns
        -------
        np.ndarray of shape (N, d_out)
            Output layer class probabilities p
        """

        _, z = forward_propagation(x, self.Ws, self.bs)

        return softmax(z)

    def predict(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """Predict the class indices.

        Parameters
        ----------
        x : np.ndarray of shape (N, d_in)
            Input layer activation values

        Returns
        -------
        np.ndarray of shape (N,)
            Output layer class indices
        """

        _, z = forward_propagation(x, self.Ws, self.bs)

        return np.argmax(z, axis=1)

    def save(
        self,
        path: Path,
    ) -> Self:
        """Save the classifier to a file.

        Parameters
        ----------
        path : Path
            Output file path

        Returns
        -------
        Classifier
            Saved classifier
        """

        data: dict[str, Any] = {
            "hidden_sizes": self.hidden_sizes,
            "learning_rate": self.learning_rate,
            "stop_tolerance": self.stop_tolerance,
            "max_epochs": self.max_epochs,
            "seed": self.seed,
            **{f"W{i}": W for i, W in enumerate(self.Ws)},
            **{f"b{i}": b for i, b in enumerate(self.bs)},
            "Cs": self.Cs,
        }

        np.savez(path.with_suffix(".npz"), **data)

        return self

    @classmethod
    def load(
        cls,
        path: Path,
    ) -> Self:
        """Load the classifier from a file.

        Parameters
        ----------
        path : Path
            Input file path

        Returns
        -------
        Classifier
            Loaded classifier
        """

        with np.load(path.with_suffix(".npz")) as data:
            classifier = cls(
                hidden_sizes=data["hidden_sizes"].tolist(),
                learning_rate=data["learning_rate"].item(),
                stop_tolerance=data["stop_tolerance"].item(),
                max_epochs=data["max_epochs"].item(),
                seed=data["seed"].item(),
            )

            L = len(classifier.hidden_sizes) + 1

            classifier.Ws = [data[f"W{i}"] for i in range(L)]
            classifier.bs = [data[f"b{i}"] for i in range(L)]
            classifier.Cs = data["Cs"].tolist()

        return classifier
