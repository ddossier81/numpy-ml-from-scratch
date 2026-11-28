"""Classic machine learning algorithms implemented from scratch with NumPy."""

from mlscratch.clustering import bisecting_kmeans, kmeans
from mlscratch.knn import KDTreeKNNClassifier, KNNClassifier, KNNRegressor
from mlscratch.linear import (
    GradientDescentRegression,
    NormalEquationRegression,
    polynomial_features,
)
from mlscratch.logistic import LogisticRegression, PolynomialLogisticRegression, map_features
from mlscratch.metrics import BinaryMetrics, accuracy, mean_squared_error
from mlscratch.preprocessing import Standardizer, train_test_split
from mlscratch.selection import ForwardSelectionResult, forward_selection

__all__ = [
    "BinaryMetrics",
    "ForwardSelectionResult",
    "GradientDescentRegression",
    "KDTreeKNNClassifier",
    "KNNClassifier",
    "KNNRegressor",
    "LogisticRegression",
    "NormalEquationRegression",
    "PolynomialLogisticRegression",
    "Standardizer",
    "accuracy",
    "bisecting_kmeans",
    "forward_selection",
    "kmeans",
    "map_features",
    "mean_squared_error",
    "polynomial_features",
    "train_test_split",
]
