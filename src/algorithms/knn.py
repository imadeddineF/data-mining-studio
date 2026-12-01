"""TP1 — k-Nearest Neighbours (k-NN), written with plain loops."""

import math

import numpy as np


def euclidean_distance(a, b):
    """d(a, b) = sqrt( (a1-b1)² + (a2-b2)² + ... + (an-bn)² )"""
    a = np.atleast_1d(a)                       # a and b are full ROWS (all columns);
    b = np.atleast_1d(b)                       # a single value becomes a 1-column row
    total = 0.0
    for col in range(len(a)):                  # works for 1 column or 1000 columns
        total += (a[col] - b[col]) ** 2        # square the difference, ADD it to the total
    return math.sqrt(total)                    # sqrt only ONCE, after all columns are added


def distances(X_test, X_train):
    """Table D where D[i][j] = distance between test example i and training example j.

    X_test[i] and X_train[j] are whole rows, so each D[i, j] uses every column.
    """
    X_test = np.asarray(X_test, dtype=float)
    X_train = np.asarray(X_train, dtype=float)
    if X_test.ndim == 1:                       # data with only one column → make it a table
        X_test = X_test.reshape(-1, 1)
    if X_train.ndim == 1:
        X_train = X_train.reshape(-1, 1)
    D = np.zeros((len(X_test), len(X_train)))  # empty table
    for i in range(len(X_test)):               # every test example
        for j in range(len(X_train)):          # against every training example
            D[i, j] = euclidean_distance(X_test[i], X_train[j])
    return D


def knn_predict(X_train, y_train, X_test, k, n_classes, D=None):
    """For each test example: take the k closest training examples and vote.

    Tie between classes → the class of the closest neighbour among the tied
    classes wins. D (the distance table) can be passed to reuse it for several k.
    """
    if D is None:
        D = distances(X_test, X_train)         # compute all distances once
    predictions = []
    for i in range(len(X_test)):
        order = np.argsort(D[i])               # training rows sorted from closest to farthest
        neighbours = order[:k]                 # keep the k closest
        classes = [y_train[j] for j in neighbours]   # their classes (closest first)

        votes = [0] * n_classes                # one counter per class
        for c in classes:
            votes[c] += 1                      # each neighbour votes for its class

        best = max(votes)                      # highest number of votes
        tied = [c for c in range(n_classes) if votes[c] == best]   # classes with that score
        if len(tied) == 1:
            predictions.append(tied[0])        # clear winner
        else:
            for c in classes:                  # tie: walk from the closest neighbour
                if c in tied:
                    predictions.append(c)      # first one in a tied class wins
                    break
    return np.array(predictions)
