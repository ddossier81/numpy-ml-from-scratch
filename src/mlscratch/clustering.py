"""k-means and bisecting k-means."""

import numpy as np

from mlscratch._validation import as_2d
from mlscratch.knn import squared_distances


def kmeans(X, k: int, *, max_iter: int = 100, rng: np.random.Generator | int | None = None):
    """Lloyd's k-means algorithm.

    Centres start at ``k`` distinct random observations. Assignment and
    update steps alternate until the assignment stops changing.

    Returns
    -------
    labels : ndarray of shape (n,)
        Index of the cluster of every observation.
    centers : ndarray of shape (k, p)
    sse : float
        Sum of squared distances from every observation to its centre.
    """
    X = as_2d(X)
    rng = np.random.default_rng(rng)
    n = len(X)

    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and the number of observations ({n}), got {k}")

    centers = X[rng.choice(n, size=k, replace=False)].copy()
    labels = np.full(n, -1)

    for _ in range(max_iter):
        new_labels = squared_distances(X, centers).argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        for cluster in range(k):
            members = X[labels == cluster]
            # A centre that lost all its points is moved onto a random observation.
            centers[cluster] = members.mean(axis=0) if len(members) else X[rng.integers(n)]

    sse = float(squared_distances(X, centers)[np.arange(n), labels].sum())
    return labels, centers, sse


def bisecting_kmeans(X, k: int, n_trials: int = 10, seed: int | None = None) -> np.ndarray:
    """Divisive clustering that repeatedly splits the largest cluster in two.

    Starts with all observations in one cluster. Each step runs 2-means on
    the largest cluster ``n_trials`` times from different starting points and
    keeps the split with the lowest sum of squared errors, until there are
    ``k`` clusters.

    Reference: Steinbach, Karypis and Kumar, "A comparison of document
    clustering techniques", KDD Workshop on Text Mining, 2000.

    Returns
    -------
    labels : ndarray of shape (n,)
        Cluster index (0 to k - 1) of every observation.
    """
    X = as_2d(X)
    n = len(X)

    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and the number of observations ({n}), got {k}")
    if n_trials < 1:
        raise ValueError(f"n_trials must be at least 1, got {n_trials}")

    rng = np.random.default_rng(seed)
    clusters = [np.arange(n)]

    while len(clusters) < k:
        largest = max(range(len(clusters)), key=lambda i: len(clusters[i]))
        members = clusters.pop(largest)

        best_labels, best_sse = None, np.inf
        for _ in range(n_trials):
            labels, _, sse = kmeans(X[members], 2, rng=rng)
            # Duplicate points can leave one side empty; such a split is useless.
            if sse < best_sse and 0 < labels.sum() < len(labels):
                best_labels, best_sse = labels, sse

        if best_labels is None:
            # Every trial failed, which only happens when all points coincide.
            best_labels = np.arange(len(members)) % 2

        clusters.append(members[best_labels == 0])
        clusters.append(members[best_labels == 1])

    result = np.empty(n, dtype=int)
    for index, members in enumerate(clusters):
        result[members] = index
    return result
