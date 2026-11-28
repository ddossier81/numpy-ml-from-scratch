"""Greedy forward feature selection."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from mlscratch._validation import as_2d, check_same_length
from mlscratch.metrics import BinaryMetrics
from mlscratch.preprocessing import train_test_split


@dataclass
class ForwardSelectionResult:
    """Outcome of :func:`forward_selection`."""

    #: Column indices in the order they were added.
    selected: list[int] = field(default_factory=list)
    #: Score of the model after each addition; ``scores[i]`` belongs to ``selected[:i + 1]``.
    scores: list[float] = field(default_factory=list)

    @property
    def best_score(self) -> float:
        return self.scores[-1] if self.scores else 0.0


def f1_score(y_true, y_pred) -> float:
    return BinaryMetrics.from_predictions(y_true, y_pred).f_score()


def forward_selection(
    make_model: Callable[[], object],
    X,
    y,
    *,
    score: Callable[[np.ndarray, np.ndarray], float] = f1_score,
    test_size: float = 0.2,
    seed: int | None = 0,
) -> ForwardSelectionResult:
    """Pick features one at a time, each time adding the one that improves the score most.

    Starts from no features and stops as soon as no remaining feature improves
    the score. Every candidate is trained on the same 80% and scored on the
    same 20% of the data, so differences between candidates come from the
    features and not from the luck of the split.

    Parameters
    ----------
    make_model : callable
        Returns a new, unfitted model with ``fit(X, y)`` and ``predict(X)``.
    X, y : array-like
        Data used for the selection. Keep a separate validation set aside to
        judge the final model: the score reported here is optimistic because
        the features were chosen to maximise it.
    score : callable
        ``score(y_true, y_pred)``, higher is better. Defaults to the F1 score.
    test_size, seed
        Control the internal split.
    """
    X = as_2d(X)
    y = np.asarray(y).ravel()
    check_same_length(X, y)

    X_fit, X_eval, y_fit, y_eval = train_test_split(X, y, test_size=test_size, seed=seed)

    def evaluate(features: list[int]) -> float:
        model = make_model()
        model.fit(X_fit[:, features], y_fit)
        return score(y_eval, model.predict(X_eval[:, features]))

    result = ForwardSelectionResult()
    remaining = list(range(X.shape[1]))

    while remaining:
        candidate_scores = [evaluate(result.selected + [feature]) for feature in remaining]
        best = int(np.argmax(candidate_scores))

        if candidate_scores[best] <= result.best_score:
            break

        result.selected.append(remaining.pop(best))
        result.scores.append(candidate_scores[best])

    return result
