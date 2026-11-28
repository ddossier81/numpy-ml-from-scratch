"""k-nearest-neighbour models."""

import numpy as np
from scipy.spatial import KDTree

from mlscratch._validation import as_2d, check_fitted, check_same_length

# Upper bound on the entries of one distance block (about 200 MB of float64).
_MAX_BLOCK_ENTRIES = 25_000_000


def squared_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance between every row of ``A`` and every row of ``B``.

    Uses ``|a - b|^2 = |a|^2 - 2 a.b + |b|^2``, which turns the work into one
    matrix product instead of a Python loop over pairs.
    """
    distances = (A**2).sum(axis=1)[:, None] - 2.0 * (A @ B.T) + (B**2).sum(axis=1)[None, :]
    # Rounding can leave tiny negative values where the true distance is 0.
    return np.maximum(distances, 0.0, out=distances)


class _KNNBase:
    """Stores the training data and finds nearest neighbours by exhaustive search."""

    def __init__(self, k: int = 5):
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        self.k = k
        self.X_train_ = None
        self.y_train_ = None

    def fit(self, X, y):
        """Memorise the training data. k-NN is a lazy learner: all work happens at prediction."""
        X = as_2d(X)
        y = np.asarray(y)
        check_same_length(X, y)
        if self.k > len(X):
            raise ValueError(f"k={self.k} is larger than the number of training samples ({len(X)})")

        self.X_train_ = X
        self.y_train_ = y
        return self

    def _query(self, X) -> np.ndarray:
        check_fitted(self, "X_train_")
        X = as_2d(X)
        if X.shape[1] != self.X_train_.shape[1]:
            raise ValueError(
                f"X has {X.shape[1]} features, but the model was fitted with {self.X_train_.shape[1]}"
            )
        return X

    def kneighbors(self, X) -> np.ndarray:
        """Indices of the ``k`` nearest training samples for every row of ``X``, nearest first."""
        X = self._query(X)
        neighbours = np.empty((len(X), self.k), dtype=np.intp)

        # The full distance matrix can be far larger than memory (MNIST: 10,000 x 60,000),
        # so it is built and reduced one block of query rows at a time.
        block = max(1, _MAX_BLOCK_ENTRIES // len(self.X_train_))
        for start in range(0, len(X), block):
            distances = squared_distances(X[start:start + block], self.X_train_)
            rows = np.arange(len(distances))[:, None]

            # argpartition finds the k smallest in linear time; only those k are then sorted.
            nearest = np.argpartition(distances, self.k - 1, axis=1)[:, :self.k]
            order = np.argsort(distances[rows, nearest], axis=1)
            neighbours[start:start + block] = nearest[rows, order]

        return neighbours


class KNNRegressor(_KNNBase):
    """Predicts the mean target of the ``k`` nearest training samples."""

    def fit(self, X, y):
        return super().fit(X, np.asarray(y, dtype=float))

    def predict(self, X) -> np.ndarray:
        return self.y_train_[self.kneighbors(X)].mean(axis=1)


class KNNClassifier(_KNNBase):
    """Predicts the most common label among the ``k`` nearest training samples.

    Ties are resolved in favour of the label that sorts first, which makes
    predictions deterministic.
    """

    def fit(self, X, y):
        super().fit(X, y)
        # Votes are counted on integer codes, so labels can be strings or any sortable type.
        self.classes_, self._codes = np.unique(self.y_train_, return_inverse=True)
        return self

    def predict(self, X) -> np.ndarray:
        neighbours = self.kneighbors(X)
        neighbour_codes = self._codes[neighbours]

        votes = np.zeros((len(neighbour_codes), len(self.classes_)), dtype=np.intp)
        rows = np.repeat(np.arange(len(neighbour_codes)), self.k)
        np.add.at(votes, (rows, neighbour_codes.ravel()), 1)

        return self.classes_[votes.argmax(axis=1)]


class KDTreeKNNClassifier(KNNClassifier):
    """k-NN classifier that finds neighbours with a k-d tree instead of exhaustive search.

    Building the tree costs ``O(n log n)`` once; each query then costs roughly
    ``O(log n)`` in low dimensions instead of ``O(n)``. The advantage fades as
    the number of features grows, because the tree can prune less and less.
    """

    def __init__(self, k: int = 5, leaf_size: int = 16):
        super().__init__(k)
        self.leaf_size = leaf_size
        self._tree = None

    def fit(self, X, y):
        super().fit(X, y)
        self._tree = KDTree(self.X_train_, leafsize=self.leaf_size)
        return self

    def kneighbors(self, X) -> np.ndarray:
        X = self._query(X)
        _, neighbours = self._tree.query(X, k=self.k)
        # SciPy drops the neighbour axis when k is 1.
        return neighbours.reshape(len(X), self.k)
