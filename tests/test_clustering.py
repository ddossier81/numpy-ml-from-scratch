import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from mlscratch import bisecting_kmeans, kmeans


@pytest.fixture
def blobs():
    return make_blobs(n_samples=400, centers=4, cluster_std=0.6, random_state=3)


def test_kmeans_recovers_well_separated_blobs(blobs):
    X, truth = blobs

    best = max((kmeans(X, 4, rng=seed) for seed in range(5)), key=lambda result: -result[2])
    labels, centers, sse = best

    assert adjusted_rand_score(truth, labels) > 0.99
    assert centers.shape == (4, 2)
    # Each centre is the mean of its members, and the SSE is measured from those centres.
    for cluster in range(4):
        np.testing.assert_allclose(centers[cluster], X[labels == cluster].mean(axis=0))
    assert sse == pytest.approx(sum(((X[labels == c] - centers[c]) ** 2).sum() for c in range(4)))


def test_kmeans_with_one_cluster_puts_the_centre_at_the_mean(blobs):
    X, _ = blobs
    labels, centers, _ = kmeans(X, 1, rng=0)

    assert (labels == 0).all()
    np.testing.assert_allclose(centers[0], X.mean(axis=0))


def test_bisecting_kmeans_recovers_well_separated_blobs(blobs):
    X, truth = blobs

    labels = bisecting_kmeans(X, 4, n_trials=10, seed=0)

    assert labels.shape == (400,)
    assert set(labels) == {0, 1, 2, 3}
    assert adjusted_rand_score(truth, labels) > 0.99


@pytest.mark.parametrize("k", [1, 2, 5, 9])
def test_bisecting_kmeans_returns_exactly_k_non_empty_clusters(blobs, k):
    X, _ = blobs

    labels = bisecting_kmeans(X, k, n_trials=3, seed=1)

    assert sorted(set(labels)) == list(range(k))


def test_bisecting_kmeans_is_reproducible(blobs):
    X, _ = blobs

    np.testing.assert_array_equal(bisecting_kmeans(X, 5, seed=42), bisecting_kmeans(X, 5, seed=42))


def test_bisecting_kmeans_survives_duplicate_points():
    X = np.zeros((10, 2))

    labels = bisecting_kmeans(X, 3, n_trials=2, seed=0)

    assert sorted(set(labels)) == [0, 1, 2]


def test_invalid_arguments_are_rejected(blobs):
    X, _ = blobs

    with pytest.raises(ValueError, match="k must be between"):
        kmeans(X, 0)
    with pytest.raises(ValueError, match="k must be between"):
        bisecting_kmeans(X, 401)
    with pytest.raises(ValueError, match="n_trials"):
        bisecting_kmeans(X, 2, n_trials=0)
