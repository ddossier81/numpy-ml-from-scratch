"""Linear and polynomial regression."""

import numpy as np

from mlscratch._validation import as_2d, check_fitted, check_same_length


def polynomial_features(X, degree: int) -> np.ndarray:
    """Build the design matrix ``[1, x_1..x_n, x_1^2..x_n^2, ..., x_1^d..x_n^d]``.

    Every feature is raised to each power up to ``degree``. Products between
    different features are not included.
    """
    if degree < 1:
        raise ValueError(f"degree must be at least 1, got {degree}")

    X = as_2d(X)
    powers = [X**d for d in range(1, degree + 1)]
    return np.hstack([np.ones((len(X), 1)), *powers])


class _PolynomialRegression:
    def __init__(self, degree: int = 1):
        if degree < 1:
            raise ValueError(f"degree must be at least 1, got {degree}")
        self.degree = degree
        self.beta_ = None

    def predict(self, X) -> np.ndarray:
        check_fitted(self, "beta_")
        return polynomial_features(X, self.degree) @ self.beta_


class NormalEquationRegression(_PolynomialRegression):
    """Least-squares polynomial regression solved in closed form.

    Minimises the squared error exactly. The system is solved with a
    least-squares routine instead of inverting ``X^T X`` explicitly, which stays
    accurate when features are strongly correlated, as high powers of the same
    variable are.
    """

    def fit(self, X, y):
        design = polynomial_features(X, self.degree)
        y = np.asarray(y, dtype=float).ravel()
        check_same_length(design, y)

        self.beta_, *_ = np.linalg.lstsq(design, y, rcond=None)
        return self


class GradientDescentRegression(_PolynomialRegression):
    """Polynomial regression fitted with batch gradient descent.

    Minimises the cost ``J(beta) = 1 / (2m) * sum((X beta - y)^2)``, starting
    from ``beta = 0``. The cost after every update is kept in ``cost_history_``.
    """

    def __init__(self, degree: int = 1, learning_rate: float = 0.01, n_iterations: int = 1000):
        super().__init__(degree)
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.cost_history_ = None

    def fit(self, X, y):
        design = polynomial_features(X, self.degree)
        y = np.asarray(y, dtype=float).ravel()
        check_same_length(design, y)

        m = len(y)
        beta = np.zeros(design.shape[1])
        history = np.empty(self.n_iterations)

        for iteration in range(self.n_iterations):
            beta -= self.learning_rate * (design.T @ (design @ beta - y)) / m
            history[iteration] = np.sum((design @ beta - y) ** 2) / (2 * m)

        self.beta_ = beta
        self.cost_history_ = history
        return self
