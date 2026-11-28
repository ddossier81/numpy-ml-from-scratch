"""Input checks shared by the models."""

import numpy as np


def as_2d(X) -> np.ndarray:
    """Return ``X`` as a float matrix; a 1-D input is treated as one feature."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError(f"X must be 1-D or 2-D, got {X.ndim} dimensions")
    return X


def check_same_length(X: np.ndarray, y: np.ndarray) -> None:
    if len(X) != len(y):
        raise ValueError(f"X and y must have the same number of samples, got {len(X)} and {len(y)}")


def check_fitted(model, attribute: str) -> None:
    if getattr(model, attribute, None) is None:
        raise RuntimeError(f"{type(model).__name__} must be fitted before it can predict")
