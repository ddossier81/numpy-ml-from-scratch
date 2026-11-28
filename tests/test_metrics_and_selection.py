import numpy as np
import pytest
from sklearn import metrics as sk

from mlscratch import (
    BinaryMetrics,
    LogisticRegression,
    Standardizer,
    accuracy,
    forward_selection,
    mean_squared_error,
    train_test_split,
)


def test_binary_metrics_match_scikit_learn():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 500)
    y_pred = np.where(rng.random(500) < 0.8, y_true, 1 - y_true)

    m = BinaryMetrics.from_predictions(y_true, y_pred)
    tn, fp, fn, tp = sk.confusion_matrix(y_true, y_pred).ravel()

    assert (m.tp, m.tn, m.fp, m.fn) == (tp, tn, fp, fn)
    assert m.accuracy == pytest.approx(sk.accuracy_score(y_true, y_pred))
    assert m.precision == pytest.approx(sk.precision_score(y_true, y_pred))
    assert m.recall == pytest.approx(sk.recall_score(y_true, y_pred))
    assert m.false_positive_rate == pytest.approx(fp / (fp + tn))
    assert m.f_score() == pytest.approx(sk.f1_score(y_true, y_pred))
    assert m.f_score(beta=2) == pytest.approx(sk.fbeta_score(y_true, y_pred, beta=2))


def test_binary_metrics_are_zero_when_undefined():
    m = BinaryMetrics.from_predictions([0, 0, 0], [0, 0, 0])

    assert (m.precision, m.recall, m.f_score()) == (0.0, 0.0, 0.0)
    assert m.accuracy == 1.0


def test_simple_metrics():
    assert mean_squared_error([1, 2, 3], [1, 2, 5]) == pytest.approx(4 / 3)
    assert accuracy(["a", "b", "c", "d"], ["a", "b", "x", "d"]) == 0.75
    with pytest.raises(ValueError):
        accuracy([1, 2], [1])


def test_train_test_split_is_a_reproducible_partition():
    X = np.arange(100).reshape(50, 2)
    y = np.arange(50)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, seed=7)
    again = train_test_split(X, y, test_size=0.2, seed=7)

    assert (len(X_train), len(X_test)) == (40, 10)
    assert sorted(np.concatenate([y_train, y_test])) == list(range(50))
    np.testing.assert_array_equal(X_train[:, 0] // 2, y_train)
    np.testing.assert_array_equal(X_test, again[1])
    assert not np.array_equal(y_test, train_test_split(X, y, test_size=0.2, seed=8)[3])


def test_standardizer_uses_only_the_statistics_it_was_fitted_on():
    train = np.array([[1.0, 10.0, 5.0], [3.0, 30.0, 5.0]])
    scaler = Standardizer().fit(train)

    np.testing.assert_allclose(scaler.transform(train), [[-1, -1, 0], [1, 1, 0]])
    np.testing.assert_allclose(scaler.transform([[5.0, 20.0, 5.0]]), [[3, 0, 0]])
    with pytest.raises(RuntimeError):
        Standardizer().transform(train)


def test_forward_selection_finds_the_informative_features():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 6))
    y = (X[:, 4] + 0.8 * X[:, 1] > 0).astype(int)

    def make_model():
        return LogisticRegression(learning_rate=0.5, n_iterations=300)

    result = forward_selection(make_model, X, y, seed=0)

    assert result.selected[:2] == [4, 1]
    assert result.scores == sorted(result.scores), "every added feature must improve the score"
    assert result.best_score > 0.95
    assert forward_selection(make_model, X, y, seed=0).selected == result.selected


def test_forward_selection_stops_when_nothing_helps():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = np.zeros(200, dtype=int)

    result = forward_selection(lambda: LogisticRegression(n_iterations=50), X, y)

    # No positives exist, so the F1 score is 0 for every candidate.
    assert result.selected == []
    assert result.best_score == 0.0
