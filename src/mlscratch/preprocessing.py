"""Splitting and scaling helpers."""

import numpy as np

from mlscratch._validation import as_2d, check_same_length


def train_test_split(X, y, test_size: float = 0.2, seed: int | None = None):
    """Shuffle the samples and split them into a training and a test part.

    Parameters
    ----------
    X, y : array-like
        Features and targets with the same number of rows.
    test_size : float
        Fraction of the samples that goes to the test part.
    seed : int, optional
        Seed for the shuffle. The same seed always gives the same split.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    X = np.asarray(X)
    y = np.asarray(y)
    check_same_length(X, y)

    indices = np.random.default_rng(seed).permutation(len(X))
    n_test = int(round(test_size * len(X)))
    test, train = indices[:n_test], indices[n_test:]

    return X[train], X[test], y[train], y[test]


class Standardizer:
    """Scales every feature to zero mean and unit variance.

    The statistics are learned from the data passed to :meth:`fit` only, so
    fitting on the training set and transforming the test set with the same
    object keeps information about the test set out of the model.
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X) -> "Standardizer":
        X = as_2d(X)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        # A constant feature carries no information; dividing by 1 leaves it at 0.
        self.std_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, X) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Standardizer must be fitted before it can transform")
        return (as_2d(X) - self.mean_) / self.std_

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)
