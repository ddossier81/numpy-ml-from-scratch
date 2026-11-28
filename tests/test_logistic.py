import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression

from mlscratch import LogisticRegression, PolynomialLogisticRegression, accuracy, map_features
from mlscratch.logistic import sigmoid


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    logits = 0.5 + 2.0 * X[:, 0] - 1.0 * X[:, 1]
    y = (rng.random(400) < 1 / (1 + np.exp(-logits))).astype(int)
    return X, y


def test_sigmoid_is_stable_at_the_extremes():
    np.testing.assert_allclose(sigmoid(np.array([-1e4, 0.0, 1e4])), [0.0, 0.5, 1.0], atol=1e-12)


def test_map_features_layout():
    np.testing.assert_array_equal(map_features([2.0], [3.0], 2), [[1, 2, 3, 4, 6, 9]])
    assert map_features(np.ones(5), np.ones(5), 3).shape == (5, 10)


def test_matches_unregularised_scikit_learn(data):
    X, y = data

    ours = LogisticRegression(learning_rate=0.5, n_iterations=5000).fit(X, y)
    reference = SklearnLogisticRegression(C=np.inf).fit(X, y)

    np.testing.assert_allclose(ours.beta_[0], reference.intercept_[0], atol=1e-3)
    np.testing.assert_allclose(ours.beta_[1:], reference.coef_[0], atol=1e-3)


def test_cost_starts_near_log_two_and_decreases(data):
    X, y = data
    model = LogisticRegression(learning_rate=0.1, n_iterations=300).fit(X, y)

    # With beta = 0 every probability is 0.5, so the cost is log(2) before the first step.
    assert model.cost_history_[0] < np.log(2)
    assert (np.diff(model.cost_history_) < 0).all()


def test_predict_applies_the_threshold(data):
    X, y = data
    model = LogisticRegression(n_iterations=200).fit(X, y)
    probabilities = model.predict_proba(X)

    np.testing.assert_array_equal(model.predict(X), (probabilities >= 0.5).astype(int))
    assert model.predict(X, threshold=0.9).sum() < model.predict(X, threshold=0.1).sum()


def test_polynomial_model_separates_a_circle():
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, size=(600, 2))
    y = (X[:, 0] ** 2 + X[:, 1] ** 2 < 1.5).astype(int)

    linear = LogisticRegression(learning_rate=0.5, n_iterations=2000).fit(X, y)
    quadratic = PolynomialLogisticRegression(2, learning_rate=0.5, n_iterations=2000).fit(X, y)

    # No straight line separates the inside of a circle from the outside.
    assert accuracy(y, linear.predict(X)) < 0.75
    assert accuracy(y, quadratic.predict(X)) > 0.95


def test_invalid_use_is_rejected(data):
    X, y = data

    with pytest.raises(ValueError, match="labels 0 and 1"):
        LogisticRegression().fit(X, y + 1)
    with pytest.raises(ValueError, match="exactly 2 features"):
        PolynomialLogisticRegression().fit(np.ones((4, 3)), [0, 1, 0, 1])
    with pytest.raises(RuntimeError, match="must be fitted"):
        LogisticRegression().predict(X)
