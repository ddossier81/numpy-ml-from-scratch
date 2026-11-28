"""Plot helpers used by the notebooks."""

import matplotlib.pyplot as plt
import numpy as np


def plot_decision_regions(model, X, y, *, ax=None, resolution: int = 200, margin: float = 0.5,
                          class_names=None, title: str | None = None):
    """Colour the plane by the class a fitted two-feature classifier predicts, with the data on top.

    Parameters
    ----------
    model : object
        Fitted classifier whose ``predict`` accepts an (n, 2) array.
    X : array-like of shape (n, 2)
        Points to draw.
    y : array-like of shape (n,)
        Their true labels; any sortable type.
    class_names : sequence, optional
        Legend entries, in the sorted order of the labels.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.shape[1] != 2:
        raise ValueError("plot_decision_regions needs exactly two features")

    ax = ax or plt.gca()
    classes = np.unique(y)
    colors = plt.get_cmap("tab10").colors[:len(classes)]

    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - margin, X[:, 0].max() + margin, resolution),
        np.linspace(X[:, 1].min() - margin, X[:, 1].max() + margin, resolution),
    )
    predicted = model.predict(np.column_stack([xx.ravel(), yy.ravel()]))
    # Labels may be strings; contourf needs numbers.
    codes = np.searchsorted(classes, predicted).reshape(xx.shape)

    ax.contourf(xx, yy, codes, levels=np.arange(len(classes) + 1) - 0.5, colors=colors, alpha=0.25)
    for index, label in enumerate(classes):
        mask = y == label
        name = class_names[index] if class_names is not None else str(label)
        ax.scatter(X[mask, 0], X[mask, 1], s=18, color=colors[index], edgecolor="k",
                   linewidth=0.3, label=name)

    if title:
        ax.set_title(title)
    ax.legend(loc="best", fontsize="small")
    return ax
