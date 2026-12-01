"""TP1 — k-Nearest Neighbours (k-NN)."""

import math

import numpy as np


def euclidean_distance(a, b):
    """d(a, b) = sqrt( (a1-b1)² + (a2-b2)² + ... + (an-bn)² )"""
    a = np.atleast_1d(a)  # a and b are full ROWS (all columns);
    b = np.atleast_1d(b)  # a single value becomes a 1-column row
    total = 0.0
    for col in range(len(a)):  # works for 1 column or 1000 columns
        total += (a[col] - b[col]) ** 2  # square the difference, ADD it to the total
    return math.sqrt(total)  # sqrt only ONCE, after all columns are added


def distances(X_test, X_train):
    """Table D where D[i][j] = distance between test example i and training example j.

    X_test[i] and X_train[j] are whole rows, so each D[i, j] uses every column.
    """
    X_test = np.asarray(X_test, dtype=float)
    X_train = np.asarray(X_train, dtype=float)
    if X_test.ndim == 1:  # data with only one column → make it a table
        X_test = X_test.reshape(-1, 1)
    if X_train.ndim == 1:
        X_train = X_train.reshape(-1, 1)
    test_squared_norms = (X_test ** 2).sum(axis=1)
    train_squared_norms = (X_train ** 2).sum(axis=1)
    dot_products = X_test @ X_train.T
    # Expand ||a - b||² without allocating a test × train × features array.
    squared_distances = test_squared_norms[:, None] + train_squared_norms[None, :]
    squared_distances = squared_distances - 2 * dot_products
    nonnegative_distances = np.maximum(squared_distances, 0.0)
    return np.sqrt(nonnegative_distances)


def knn_predict(X_train, y_train, X_test, k, n_classes, D=None):
    """For each test example: take the k closest training examples and vote.

    Tie between classes → the class of the closest neighbour among the tied
    classes wins. D (the distance table) can be passed to reuse it for several k.
    """
    if D is None:
        D = distances(X_test, X_train)  # compute all distances once
    predictions = []
    for i in range(len(X_test)):
        order = np.argsort(D[i])  # training rows sorted from closest to farthest
        neighbours = order[:k]  # keep the k closest
        classes = [y_train[j] for j in neighbours]  # their classes (closest first)

        votes = [0] * n_classes  # one counter per class
        for c in classes:
            votes[c] += 1  # each neighbour votes for its class

        best = max(votes)  # highest number of votes
        tied = [c for c in range(n_classes) if votes[c] == best]  # classes with that score
        if len(tied) == 1:
            predictions.append(tied[0])  # clear winner
        else:
            for c in classes:  # tie: walk from the closest neighbour
                if c in tied:
                    predictions.append(c)  # first one in a tied class wins
                    break
    return np.array(predictions)


def knn_sweep(X_train, y_train, X_test, max_k, n_classes):
    """Return predictions for each k from 1 to max_k, sorting each row once."""
    max_k = min(max_k, len(y_train))
    predictions = np.empty((len(X_test), max_k), dtype=int)
    if max_k == 0:
        return predictions

    # Limit each distance matrix to about one million entries.
    batch_size = max(1, 1_000_000 // len(y_train))
    for start in range(0, len(X_test), batch_size):
        end = min(start + batch_size, len(X_test))
        batch_distances = distances(X_test[start:end], X_train)
        for test_index, row_distances in enumerate(batch_distances, start=start):
            neighbors = np.argsort(row_distances)[:max_k]
            neighbor_classes = y_train[neighbors]
            votes = [0] * n_classes
            winning_class = neighbor_classes[0]
            first_neighbor = [max_k] * n_classes

            for rank, label in enumerate(neighbor_classes):
                votes[label] += 1
                if votes[label] == 1:
                    first_neighbor[label] = rank
                if votes[label] > votes[winning_class]:
                    winning_class = label
                elif votes[label] == votes[winning_class]:
                    if first_neighbor[label] < first_neighbor[winning_class]:
                        winning_class = label
                predictions[test_index, rank] = winning_class
    return predictions
