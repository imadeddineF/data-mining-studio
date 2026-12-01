"""Helpers shared by all TP algorithms: data split, normalisation, evaluation.

Convention: X is a 2-D numpy array (one row = one example),
y holds class numbers 0, 1, …, K-1.
"""

import numpy as np


def train_test_split(n, test_ratio=0.2, seed=43):
    """Shuffle the row numbers 0..n-1, the first part is the test set."""
    rng = np.random.default_rng(seed)          # random generator (same seed = same split)
    idx = rng.permutation(n)                   # row numbers in a random order
    n_test = int(round(test_ratio * n))        # how many rows go to the test set
    test = idx[:n_test]                        # the first n_test rows → test
    train = idx[n_test:]                       # all the others → training
    return train, test


def zscore(X_train, X_test):
    """z = (x - mean) / std, with mean and std of the TRAINING set only."""
    mean = X_train.mean(axis=0)                # mean of each column (training only)
    std = X_train.std(axis=0)                  # standard deviation of each column
    std[std == 0] = 1.0                        # constant column: avoid dividing by 0
    X_train_z = (X_train - mean) / std         # normalise training
    X_test_z = (X_test - mean) / std           # normalise test with the SAME mean/std
    return X_train_z, X_test_z


def confusion_matrix(y_true, y_pred, k):
    """cm[i][j] = how many examples of real class i were predicted as class j."""
    cm = np.zeros((k, k), dtype=int)           # k × k table full of zeros
    for real, pred in zip(y_true, y_pred):     # go through every test example
        cm[real, pred] += 1                    # add 1 in the right cell
    return cm


def evaluate(y_true, y_pred, k):
    """Accuracy + Precision / Recall / F1 per class, then their average (macro)."""
    cm = confusion_matrix(y_true, y_pred, k)
    precision, recall, f1 = [], [], []
    for c in range(k):                         # one class at a time
        tp = cm[c, c]                          # true positives: real c, predicted c
        fp = cm[:, c].sum() - tp               # false positives: predicted c but not c
        fn = cm[c, :].sum() - tp               # false negatives: real c but missed
        p = tp / (tp + fp) if tp + fp > 0 else 0.0          # precision
        r = tp / (tp + fn) if tp + fn > 0 else 0.0          # recall
        f = 2 * p * r / (p + r) if p + r > 0 else 0.0       # F1 = harmonic mean of p and r
        precision.append(p)
        recall.append(r)
        f1.append(f)
    accuracy = np.trace(cm) / cm.sum()         # correct predictions (diagonal) / total
    return {
        "Accuracy": accuracy,
        "Precision": np.mean(precision),       # macro average = simple mean over classes
        "Recall": np.mean(recall),
        "F1-score": np.mean(f1),
        "cm": cm,
        "per_class": {"Precision": np.array(precision),
                      "Recall": np.array(recall),
                      "F1-score": np.array(f1)},
    }
