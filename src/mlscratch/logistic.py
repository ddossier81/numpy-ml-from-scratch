"""Binary logistic regression."""

import numpy as np

from mlscratch._validation import as_2d, check_fitted, check_same_length

_EPSILON = 1e-15


def sigmoid(z) -> np.ndarray:
    """Logistic function ``1 / (1 + exp(-z))``."""
    # Beyond +-500 the result is 0 or 1 in float64 anyway; clipping avoids overflow in exp.
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def map_features(x1, x2, degree: int) -> np.ndarray:
    """All monomials ``x1^i * x2^j`` with ``i + j <= degree``, starting with the constant 1.

    For degree 2 the columns are ``1, x1, x2, x1^2, x1*x2, x2^2``.
    """
    if degree < 1:
        raise ValueError(f"degree must be at least 1, got {degree}")

    x1 = np.asarray(x1, dtype=float).ravel()
    x2 = np.asarray(x2, dtype=float).ravel()
    columns = [
        x1 ** (total - power) * x2**power
        for total in range(degree + 1)
        for power in range(total + 1)
    ]
    return np.column_stack(columns)


class LogisticRegression:
    """Logistic regression for labels 0 and 1, fitted with batch gradient descent.

    Minimises the mean cross-entropy, starting from ``beta = 0``. The cost
    after every update is kept in ``cost_history_``.
    """

    def __init__(self, learning_rate: float = 0.1, n_iterations: int = 1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.beta_ = None
        self.cost_history_ = None

    def _design(self, X) -> np.ndarray:
        X = as_2d(X)
        return np.hstack([np.ones((len(X), 1)), X])

    def fit(self, X, y):
        design = self._design(X)
        y = np.asarray(y, dtype=float).ravel()
        check_same_length(design, y)
        if not np.isin(y, (0, 1)).all():
            raise ValueError("y must contain only the labels 0 and 1")

        m = len(y)
        beta = np.zeros(design.shape[1])
        history = np.empty(self.n_iterations)

        for iteration in range(self.n_iterations):
            beta -= self.learning_rate * (design.T @ (sigmoid(design @ beta) - y)) / m

            # log(0) is undefined, so probabilities are kept a hair away from 0 and 1.
            p = np.clip(sigmoid(design @ beta), _EPSILON, 1 - _EPSILON)
            history[iteration] = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

        self.beta_ = beta
        self.cost_history_ = history
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Estimated probability of class 1 for every row of ``X``."""
        check_fitted(self, "beta_")
        return sigmoid(self._design(X) @ self.beta_)

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


class PolynomialLogisticRegression(LogisticRegression):
    """Logistic regression on polynomial combinations of exactly two features.

    The two inputs are expanded with :func:`map_features`, which lets the
    decision boundary curve: degree 2 can represent ellipses and parabolas.
    """

    def __init__(self, degree: int = 2, learning_rate: float = 0.1, n_iterations: int = 1000):
        super().__init__(learning_rate, n_iterations)
        self.degree = degree

    def _design(self, X) -> np.ndarray:
        X = as_2d(X)
        if X.shape[1] != 2:
            raise ValueError(f"PolynomialLogisticRegression needs exactly 2 features, got {X.shape[1]}")
        return map_features(X[:, 0], X[:, 1], self.degree)
