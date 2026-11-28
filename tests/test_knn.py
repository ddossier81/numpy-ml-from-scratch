import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from mlscratch import KDTreeKNNClassifier, KNNClassifier, KNNRegressor
from mlscratch.knn import squared_distances


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(300, 4))
    y_class = rng.integers(0, 3, size=300)
    y_value = rng.normal(size=300)
    X_test = rng.normal(size=(80, 4))
    return X_train, y_class, y_value, X_test


def test_squared_distances_match_the_definition():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(7, 3)), rng.normal(size=(5, 3))

    expected = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)

    np.testing.assert_allclose(squared_distances(A, B), expected, atol=1e-12)
    assert (squared_distances(A, A) >= 0).all()


@pytest.mark.parametrize("k", [1, 3, 7, 15])
def test_regressor_matches_scikit_learn(data, k):
    X_train, _, y, X_test = data

    ours = KNNRegressor(k).fit(X_train, y).predict(X_test)
    reference = KNeighborsRegressor(k, algorithm="brute").fit(X_train, y).predict(X_test)

    np.testing.assert_allclose(ours, reference)


# Odd k with distinct distances cannot tie on a binary problem, so both libraries must agree.
@pytest.mark.parametrize("model", [KNNClassifier, KDTreeKNNClassifier])
@pytest.mark.parametrize("k", [1, 3, 9])
def test_classifiers_match_scikit_learn(data, model, k):
    X_train, y, _, X_test = data
    y = y % 2

    ours = model(k).fit(X_train, y).predict(X_test)
    reference = KNeighborsClassifier(k, algorithm="brute").fit(X_train, y).predict(X_test)

    np.testing.assert_array_equal(ours, reference)


@pytest.mark.parametrize("k", [1, 4, 10])
def test_kd_tree_finds_the_same_neighbours_as_exhaustive_search(data, k):
    X_train, y, _, X_test = data

    brute = KNNClassifier(k).fit(X_train, y).kneighbors(X_test)
    tree = KDTreeKNNClassifier(k).fit(X_train, y).kneighbors(X_test)

    np.testing.assert_array_equal(brute, tree)


def test_neighbours_are_ordered_nearest_first(data):
    X_train, y, _, X_test = data
    model = KNNClassifier(6).fit(X_train, y)

    neighbours = model.kneighbors(X_test)
    distances = np.linalg.norm(X_test[:, None, :] - X_train[neighbours], axis=2)

    assert (np.diff(distances, axis=1) >= 0).all()


def test_exhaustive_search_works_in_blocks(data, monkeypatch):
    X_train, y, _, X_test = data
    expected = KNNClassifier(5).fit(X_train, y).kneighbors(X_test)

    # Force blocks of 3 query rows.
    monkeypatch.setattr("mlscratch.knn._MAX_BLOCK_ENTRIES", 3 * len(X_train))

    np.testing.assert_array_equal(KNNClassifier(5).fit(X_train, y).kneighbors(X_test), expected)


def test_classifier_handles_string_labels_and_one_feature():
    X = np.array([1.0, 1.1, 1.2, 5.0, 5.1, 5.2])
    y = np.array(["low", "low", "low", "high", "high", "high"])

    predictions = KNNClassifier(3).fit(X, y).predict([1.05, 5.05])

    assert predictions.tolist() == ["low", "high"]


def test_ties_go_to_the_label_that_sorts_first():
    X = np.array([[0.0], [1.0]])
    y = np.array(["b", "a"])

    assert KNNClassifier(2).fit(X, y).predict([[0.1]])[0] == "a"


def test_one_neighbour_reproduces_the_training_targets(data):
    X_train, y_class, y_value, _ = data

    np.testing.assert_array_equal(KNNClassifier(1).fit(X_train, y_class).predict(X_train), y_class)
    np.testing.assert_allclose(KNNRegressor(1).fit(X_train, y_value).predict(X_train), y_value)


def test_invalid_use_is_rejected(data):
    X_train, y, _, X_test = data

    with pytest.raises(ValueError, match="k must be at least 1"):
        KNNClassifier(0)
    with pytest.raises(ValueError, match="larger than the number of training samples"):
        KNNClassifier(500).fit(X_train, y)
    with pytest.raises(ValueError, match="same number of samples"):
        KNNClassifier(3).fit(X_train, y[:-1])
    with pytest.raises(RuntimeError, match="must be fitted"):
        KNNClassifier(3).predict(X_test)
    with pytest.raises(ValueError, match="features"):
        KNNClassifier(3).fit(X_train, y).predict(X_test[:, :2])
