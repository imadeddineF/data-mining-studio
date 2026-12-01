"""TP1 — k-Nearest Neighbours (k-NN)."""

import numpy as np


def distances(X_test: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """Euclidean distance between every test point and every training point.

    Result shape: (n_test, n_train).
    We expand ||a - b||² = ||a||² + ||b||² - 2·a·b. It gives the same numbers as
    the direct formula but uses much less memory on wide data (784 pixels).
    """
    test_sq = (X_test**2).sum(axis=1).reshape(-1, 1)  # ||a||², one per test row
    train_sq = (X_train**2).sum(axis=1).reshape(1, -1)  # ||b||², one per train row
    cross = X_test @ X_train.T  # a·b for every pair
    sq = test_sq + train_sq - 2 * cross
    sq = np.maximum(sq, 0.0)  # tiny negative values can appear from rounding
    return np.sqrt(sq)


def knn_predict(X_train, y_train, X_test, k: int, n_classes: int, D=None) -> np.ndarray:
    """For each test point: find the k nearest training points and take a majority vote.

    Tie between classes: the tied class of the nearest neighbour wins.
    Pass D (the distance matrix) to reuse it when trying several values of k.
    """
    if D is None:
        D = distances(X_test, X_train)

    predictions = []
    for row in D:
        # 1. indices of the k closest training points, nearest first
        nearest = np.argsort(row)[:k]
        neighbour_classes = y_train[nearest]

        # 2. count the votes of each class
        votes = np.bincount(neighbour_classes, minlength=n_classes)
        tied = np.flatnonzero(votes == votes.max())

        # 3. one winner, or break the tie with the nearest neighbour
        if len(tied) == 1:
            predictions.append(tied[0])
        else:
            for c in neighbour_classes:
                if c in tied:
                    predictions.append(c)
                    break

    return np.array(predictions)
