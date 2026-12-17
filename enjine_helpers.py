"""Reusable data-preparation helpers for the ENJINE Data Challenge."""

import numpy as np


def get_annual(x: float, cr: float) -> float:
    """Estimate annual momentum from weekly momentum and a confidence rate."""
    annual_base = ((1 - (1 - cr) * x) ** 26) * ((1 + cr * x) ** 26)
    return annual_base - 1


def get_weekly(x: float, cr: float) -> float:
    """Estimate weekly momentum from annual momentum and a confidence rate."""
    weekly_base = (1 + cr * x) ** (1 / 26)
    return weekly_base - 1


def convert2matrix(
    X_arr: np.ndarray, Y_arr: np.ndarray, look_back: int
) -> tuple[np.ndarray, np.ndarray]:
    """Create rolling feature/target windows for the Keras LSTM."""
    X, Y = [], []
    for i in range(len(X_arr) - look_back):
        end = i + look_back
        X.append(np.hstack((X_arr[i:end], Y_arr[i:end])))
        Y.append(Y_arr[end])
    return np.array(X), np.array(Y)


def split_sequences(
    sequences: np.ndarray, n_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split multivariate rows into fixed-length input windows and targets."""
    X, y = [], []
    for i in range(len(sequences)):
        end = i + n_steps
        if end > len(sequences):
            break
        seq_x = sequences[i:end, :-1]
        seq_y = sequences[end - 1, -1]
        X.append(seq_x)
        y.append(seq_y)
    return np.array(X), np.array(y)
