"""Helpers shared by all TP algorithms: data split, normalisation, evaluation.

Convention: X is a 2-D numpy array, y holds class indices 0 … K-1.
"""

import numpy as np


def train_test_split(n: int, test_ratio: float = 0.2, seed: int = 43):
    """Shuffle the row indices, then cut them into a test part and a train part."""
    idx = np.random.default_rng(seed).permutation(n)
    n_test = int(round(test_ratio * n))
    train_idx = idx[n_test:]
    test_idx = idx[:n_test]
    return train_idx, test_idx


def zscore(X_train: np.ndarray, X_test: np.ndarray):
    """Normalise with the mean and std of the TRAINING set only (no leakage)."""
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0] = 1.0  # constant column: leave it unchanged
    return (X_train - mu) / sigma, (X_test - mu) / sigma


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    """cm[i, j] = number of samples of true class i predicted as class j."""
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> dict:
    """Accuracy, and precision / recall / F1 per class then averaged (macro).

    For class c:  TP = cm[c, c],  FP = column c minus TP,  FN = row c minus TP
        Precision = TP / (TP + FP)    Recall = TP / (TP + FN)
        F1 = 2 · P · R / (P + R)
    """
    cm = confusion_matrix(y_true, y_pred, k)
    precision = np.zeros(k)
    recall = np.zeros(k)
    f1 = np.zeros(k)

    for c in range(k):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        # Each score is 0 when its denominator is 0
        precision[c] = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall[c] = tp / (tp + fn) if tp + fn > 0 else 0.0
        p, r = precision[c], recall[c]
        f1[c] = 2 * p * r / (p + r) if p + r > 0 else 0.0

    return {
        "Accuracy": np.trace(cm) / cm.sum(),
        "Precision": precision.mean(),
        "Recall": recall.mean(),
        "F1-score": f1.mean(),
        "cm": cm,
        "per_class": {"Precision": precision, "Recall": recall, "F1-score": f1},
    }
