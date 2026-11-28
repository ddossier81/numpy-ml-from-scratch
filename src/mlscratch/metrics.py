"""Evaluation metrics."""

from dataclasses import dataclass

import numpy as np


def mean_squared_error(y_true, y_pred) -> float:
    """Average squared difference between targets and predictions."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    return float(np.mean((y_true - y_pred) ** 2))


def accuracy(y_true, y_pred) -> float:
    """Fraction of predictions that equal the true label."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    return float(np.mean(y_true == y_pred))


@dataclass(frozen=True)
class BinaryMetrics:
    """Confusion-matrix counts of a binary classifier and the rates derived from them.

    Labels must be 0 (negative) and 1 (positive). Every rate is defined as 0
    when its denominator is 0, for example precision when nothing was
    predicted positive.
    """

    tp: int
    tn: int
    fp: int
    fn: int

    @classmethod
    def from_predictions(cls, y_true, y_pred) -> "BinaryMetrics":
        y_true = np.asarray(y_true).astype(int).ravel()
        y_pred = np.asarray(y_pred).astype(int).ravel()
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have the same length")

        return cls(
            tp=int(np.sum((y_pred == 1) & (y_true == 1))),
            tn=int(np.sum((y_pred == 0) & (y_true == 0))),
            fp=int(np.sum((y_pred == 1) & (y_true == 0))),
            fn=int(np.sum((y_pred == 0) & (y_true == 1))),
        )

    @staticmethod
    def _ratio(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator else 0.0

    @property
    def accuracy(self) -> float:
        return self._ratio(self.tp + self.tn, self.tp + self.tn + self.fp + self.fn)

    @property
    def recall(self) -> float:
        """True positive rate (sensitivity): share of the positives that were found."""
        return self._ratio(self.tp, self.tp + self.fn)

    @property
    def false_positive_rate(self) -> float:
        """Share of the negatives that were wrongly flagged as positive."""
        return self._ratio(self.fp, self.fp + self.tn)

    @property
    def precision(self) -> float:
        """Share of the positive predictions that were correct."""
        return self._ratio(self.tp, self.tp + self.fp)

    def f_score(self, beta: float = 1.0) -> float:
        """Weighted harmonic mean of precision and recall.

        ``beta`` > 1 favours recall, ``beta`` < 1 favours precision.
        """
        precision, recall = self.precision, self.recall
        return self._ratio((1 + beta**2) * precision * recall, beta**2 * precision + recall)
