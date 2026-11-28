import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from mlscratch import (
    GradientDescentRegression,
    NormalEquationRegression,
    Standardizer,
    mean_squared_error,
    polynomial_features,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = 4.0 + X @ np.array([1.5, -2.0, 0.5]) + rng.normal(scale=0.1, size=200)
    return X, y


def test_polynomial_features_layout():
    X = np.array([[2.0, 3.0]])

    np.testing.assert_array_equal(polynomial_features(X, 3), [[1, 2, 3, 4, 9, 8, 27]])
    np.testing.assert_array_equal(polynomial_features([2.0, 3.0], 2), [[1, 2, 4], [1, 3, 9]])
    with pytest.raises(ValueError):
        polynomial_features(X, 0)


def test_normal_equation_matches_scikit_learn(data):
    X, y = data

    ours = NormalEquationRegression().fit(X, y)
    reference = LinearRegression().fit(X, y)

    np.testing.assert_allclose(ours.beta_[0], reference.intercept_)
    np.testing.assert_allclose(ours.beta_[1:], reference.coef_)
    np.testing.assert_allclose(ours.predict(X), reference.predict(X))


def test_normal_equation_recovers_a_noiseless_polynomial():
    x = np.linspace(-2, 2, 50)
    y = 1 - 3 * x + 0.5 * x**3

    model = NormalEquationRegression(degree=3).fit(x, y)

    np.testing.assert_allclose(model.beta_, [1, -3, 0, 0.5], atol=1e-9)


def test_normal_equation_matches_polyfit_at_high_degree():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 1, 80)
    y = np.sin(6 * x) + rng.normal(scale=0.05, size=80)

    ours = NormalEquationRegression(degree=6).fit(x, y).predict(x)

    np.testing.assert_allclose(ours, np.polyval(np.polyfit(x, y, 6), x), atol=1e-6)


def test_gradient_descent_converges_to_the_closed_form_solution(data):
    X, y = data
    X = Standardizer().fit_transform(X)

    exact = NormalEquationRegression().fit(X, y)
    iterative = GradientDescentRegression(learning_rate=0.1, n_iterations=500).fit(X, y)

    np.testing.assert_allclose(iterative.beta_, exact.beta_, atol=1e-6)


def test_gradient_descent_cost_history(data):
    X, y = data
    model = GradientDescentRegression(learning_rate=0.05, n_iterations=200).fit(X, y)

    assert model.cost_history_.shape == (200,)
    assert (np.diff(model.cost_history_) <= 1e-12).all(), "the cost must never increase"
    # The recorded cost is half the mean squared error of the final model.
    np.testing.assert_allclose(model.cost_history_[-1], mean_squared_error(y, model.predict(X)) / 2)


def test_gradient_descent_starts_from_zero(data):
    X, y = data
    model = GradientDescentRegression(learning_rate=0.0, n_iterations=1).fit(X, y)

    np.testing.assert_array_equal(model.beta_, np.zeros(4))


def test_predict_requires_fit():
    with pytest.raises(RuntimeError, match="must be fitted"):
        NormalEquationRegression().predict([[1.0]])
