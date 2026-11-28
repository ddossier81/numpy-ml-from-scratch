# NumPy ML from Scratch

[![CI](https://github.com/ddossier81/numpy-ml-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/ddossier81/numpy-ml-from-scratch/actions/workflows/ci.yml)

> Classic machine learning algorithms implemented from scratch in NumPy, tested against
> scikit-learn, and put to work in seven notebooks that favour careful experiments over single
> numbers.

The repository has two parts:

- **`mlscratch`**, a small library with k-nearest neighbours, linear and polynomial regression,
  logistic regression, forward feature selection, k-means and bisecting k-means. No machine
  learning framework is used in the implementations.
- **Seven notebooks** that use the library, and scikit-learn for the heavier models, on real data
  sets. Each one asks a question, runs an experiment and states what the result does and does not
  show. All notebooks are committed with their output, so they can be read directly on GitHub.

## Notebooks

| # | Notebook | Topic | Main result |
| --- | --- | --- | --- |
| 01 | [k-nearest neighbours](notebooks/01_k_nearest_neighbours.ipynb) | Bias and variance, neighbour search, MNIST | 96.9% on the full MNIST test set with plain k-NN, classified in a few seconds |
| 02 | [Linear and polynomial regression](notebooks/02_linear_and_polynomial_regression.ipynb) | Normal equation, gradient descent, model selection | On scaled features the right learning rate cuts gradient descent from 3,635 to 35 iterations |
| 03 | [Logistic regression and feature selection](notebooks/03_logistic_regression_and_feature_selection.ipynb) | Decision boundaries, forward selection | Forward selection looked successful once and lost on 46 of 50 repetitions |
| 04 | [A neural network for digits](notebooks/04_neural_network_digits.ipynb) | MLP, hyperparameter search, error analysis | 98.3% test accuracy; the ten best of 108 configurations are indistinguishable |
| 05 | [Decision trees and ensembles](notebooks/05_trees_and_ensembles.ipynb) | Overfitting, random forest, gradient boosting, leakage | One leaky feature accounts for about half of the headline F1 score |
| 06 | [Support vector machines](notebooks/06_support_vector_machines.ipynb) | Kernels, regularisation, error costs | Linear and RBF kernels are equivalent here; the decision threshold matters more |
| 07 | [Clustering and dimensionality reduction](notebooks/07_clustering_and_dimensionality_reduction.ipynb) | Bisecting k-means, PCA, MDS, t-SNE | t-SNE keeps 97% of digit separability in two dimensions; PCA keeps 57% |

## Selected results

**A k-d tree is not always faster.** In four dimensions the tree answers a query in constant time
while exhaustive search grows with the training set (left). With more features the advantage
disappears, and beyond about ten dimensions the tree is slower than a vectorised exhaustive search
(right). On MNIST's 784 pixels it is about 30 times slower.

![Neighbour search time against training set size and dimension](docs/figures/knn_search_scaling.png)

**One split is not enough to choose a model.** On a single train/test split a degree-6 polynomial
had the lowest test error. Over 200 random splits degree 4 is best on average, and which of
degrees 4 to 8 wins on any one split is close to a coin toss.

![Test error by polynomial degree over 200 splits](docs/figures/polynomial_degree_selection.png)

**Feature selection can hurt.** Greedy forward selection on 303 heart disease patients picks a
different subset almost every time, and the selected subsets score lower than simply using all 13
features (mean F1 0.72 against 0.80).

![Selection frequency of each feature and F1 of selected subsets against all features](docs/figures/forward_selection_stability.png)

**Deep trees memorise.** A decision tree without a depth limit fits the bank marketing training
set perfectly and does worse on new data than a tree of depth 3.

![Training and validation scores by tree depth](docs/figures/tree_depth_overfitting.png)

**Projections differ in what they preserve.** Three data sets, three techniques. A
nearest-neighbour classifier on the two t-SNE coordinates of the digits reaches 97% accuracy,
against 57% on the PCA coordinates. On the bank data no projection separates the classes.

![PCA, MDS and t-SNE on three data sets](docs/figures/dimensionality_reduction_comparison.png)

## The library

```python
import numpy as np
from mlscratch import KNNClassifier, Standardizer, accuracy, train_test_split

iris = np.genfromtxt("data/iris.csv", delimiter=",", skip_header=1, dtype=str)
X, y = iris[:, :4].astype(float), iris[:, 4]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, seed=0)
scaler = Standardizer().fit(X_train)

model = KNNClassifier(k=5).fit(scaler.transform(X_train), y_train)
print(accuracy(y_test, model.predict(scaler.transform(X_test))))
```

| Module | Contents |
| --- | --- |
| [`knn.py`](src/mlscratch/knn.py) | `KNNRegressor`, `KNNClassifier` (vectorised, block-wise exhaustive search), `KDTreeKNNClassifier` |
| [`linear.py`](src/mlscratch/linear.py) | `NormalEquationRegression`, `GradientDescentRegression`, `polynomial_features` |
| [`logistic.py`](src/mlscratch/logistic.py) | `LogisticRegression`, `PolynomialLogisticRegression`, `map_features` |
| [`selection.py`](src/mlscratch/selection.py) | `forward_selection` driven by any score function |
| [`clustering.py`](src/mlscratch/clustering.py) | `kmeans`, `bisecting_kmeans` |
| [`metrics.py`](src/mlscratch/metrics.py) | `BinaryMetrics` (precision, recall, false positive rate, F-beta), `accuracy`, `mean_squared_error` |
| [`preprocessing.py`](src/mlscratch/preprocessing.py) | `Standardizer`, `train_test_split` |
| [`plotting.py`](src/mlscratch/plotting.py) | `plot_decision_regions` |

Implementation notes:

- **Vectorised throughout.** The k-NN search computes all distances of a block of queries with one
  matrix product and selects neighbours with `argpartition`, which makes it about 150 times faster
  than a per-pair loop and lets it classify 10,000 MNIST images against 60,000 without running out
  of memory.
- **Numerically careful.** Least squares is solved with a least-squares routine instead of
  inverting `XᵀX`; the sigmoid and the cross-entropy are guarded against overflow and `log(0)`.
- **No information leaks.** `Standardizer` learns its statistics from the data it is fitted on
  only, and `forward_selection` scores every candidate on the same held-out split.
- **Reproducible.** Everything random takes a seed.

## Tests

52 tests check the implementations against scikit-learn and against known answers: identical
neighbours and predictions for k-NN, identical coefficients for least squares and for
unregularised logistic regression, identical confusion-matrix metrics, and recovery of
well-separated clusters.

```bash
pytest
```

## Getting started

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[notebooks,dev]"

pytest                 # run the tests
ruff check .           # lint
jupyter lab notebooks  # open the notebooks
```

To re-run a notebook from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_k_nearest_neighbours.ipynb
```

The first run of notebook 01 downloads MNIST (about 11 MB) into `data/mnist/`. Notebooks 04 and 05
run grid searches and take a few minutes each; the others finish in under a minute.

## Project structure

```text
src/mlscratch/     # the library
tests/             # pytest suite, checked against scikit-learn
notebooks/         # seven executed notebooks
data/              # data sets, with sources in data/README.md
docs/figures/      # figures exported by the notebooks
```

## Data

The data sets come from the UCI Machine Learning Repository and scikit-learn; sources and notes
are listed in [data/README.md](data/README.md). The bank marketing data is from Moro, Cortez and
Rita, "A Data-Driven Approach to Predict the Success of Bank Telemarketing", *Decision Support
Systems*, 2014.

## Limitations

- The library is written for clarity and for data that fits in memory. It has no sparse-matrix
  support, no multi-class logistic regression and no regularisation.
- `PolynomialLogisticRegression` accepts exactly two input features.
- Gradient descent uses a fixed learning rate and a fixed number of iterations, with no stopping
  criterion.
- Timings in notebook 01 depend on the machine; the orders of magnitude are what carry over.
