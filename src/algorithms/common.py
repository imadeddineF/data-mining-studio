"""Helpers shared by all TP algorithms: data split, normalisation, evaluation.

Convention: X is a 2-D numpy array (one row = one example),
y holds class numbers 0, 1, …, K-1.
"""

import numpy as np


def train_test_split(n, test_ratio=0.2, seed=43):
    """Shuffle the row numbers 0..n-1, the first part is the test set."""
    rng = np.random.default_rng(seed)  # random generator (same seed = same split)
    idx = rng.permutation(n)  # row numbers in a random order
    n_test = int(round(test_ratio * n))  # how many rows go to the test set
    test = idx[:n_test]  # the first n_test rows → test
    train = idx[n_test:]  # all the others → training
    return train, test


def zscore(X_train, X_test):
    """z = (x - mean) / std, with mean and std of the TRAINING set only."""
    mean = X_train.mean(axis=0)  # mean of each column (training only)
    std = X_train.std(axis=0)  # standard deviation of each column
    std[std == 0] = 1.0  # constant column: avoid dividing by 0
    X_train_z = (X_train - mean) / std  # normalise training
    X_test_z = (X_test - mean) / std  # normalise test with the SAME mean/std
    return X_train_z, X_test_z


def confusion_matrix(y_true, y_pred, k):
    """cm[i][j] = how many examples of real class i were predicted as class j."""
    cm = np.zeros((k, k), dtype=int)  # k × k table full of zeros
    for real, pred in zip(y_true, y_pred):  # go through every test example
        cm[real, pred] += 1  # add 1 in the right cell
    return cm


def evaluate(y_true, y_pred, k):
    """Accuracy + Precision / Recall / F1 per class, then their average (macro)."""
    cm = confusion_matrix(y_true, y_pred, k)

    precisions, recalls, f1_scores = [], [], []

    for c in range(k):  # one class at a time
        tp = cm[c, c]  # true positives: real c, predicted c
        fp = cm[:, c].sum() - tp  # false positives: predicted c but not c
        fn = cm[c, :].sum() - tp  # false negatives: real c but missed

        p = precision(tp, fp)
        r = recall(tp, fn)
        precisions.append(p)
        recalls.append(r)
        f1_scores.append(f1_score(p, r))

    return {
        "Accuracy": accuracy(cm),
        "Precision": np.mean(precisions),  # macro average = simple mean over classes
        "Recall": np.mean(recalls),
        "F1-score": np.mean(f1_scores),
        "cm": cm,
        "per_class": {
            "Precision": np.array(precisions),
            "Recall": np.array(recalls),
            "F1-score": np.array(f1_scores),
        },
    }




# ---------------------- Functions --------------------------------------------


def accuracy(cm):
    """Correct predictions divided by total predictions."""
    correct_predictions = np.trace(cm)
    total_predictions = cm.sum()
    return correct_predictions / total_predictions


def precision(true_positives, false_positives):
    """Precision = true positives / (true positives + false positives)"""
    predicted_positives = true_positives + false_positives
    if predicted_positives <= 0:
        return 0.0
    return true_positives / predicted_positives


def recall(true_positives, false_negatives):
    """Recall = true positives / (true positives + false negatives)"""
    actual_positives = true_positives + false_negatives
    if actual_positives <= 0:
        return 0.0
    return true_positives / actual_positives


def f1_score(precision_value, recall_value):
    """F1-score = 2 * precision * recall / (precision + recall)"""
    denominator = precision_value + recall_value
    if denominator <= 0:
        return 0.0
    numerator = 2 * precision_value * recall_value
    return numerator / denominator
