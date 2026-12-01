"""Supervised learning from scratch — TP1 to TP4.

Only numpy. Every function is short on purpose, so it can be read and
explained line by line:

    TP1  k-NN                 knn_predict
    TP2  Naive Bayes          GaussianNB, CategoricalNB, MultinomialNB
    TP3  Decision trees       C45 (gain ratio + pessimistic pruning)
         (CART comes from scikit-learn, as in the TP)
    TP4  Linear regression    ols_simple, ols_multiple, regression_metrics
    ---  Shared              train_test_split, evaluate, confusion_matrix

Convention: X is a 2-D numpy array, y holds class indices 0 … K-1.
"""

from __future__ import annotations

import numpy as np


# ===========================================================================
# Shared helpers
# ===========================================================================
def train_test_split(n: int, test_ratio: float = 0.2, seed: int = 43):
    """Random draw without replacement: shuffle the indices, cut once."""
    idx = np.random.default_rng(seed).permutation(n)
    n_test = int(round(test_ratio * n))
    return idx[n_test:], idx[:n_test]          # train indices, test indices


def zscore(X_train: np.ndarray, X_test: np.ndarray):
    """Normalise with the mean / std of the TRAINING set only (no leakage)."""
    mu, sigma = X_train.mean(axis=0), X_train.std(axis=0)
    sigma[sigma == 0] = 1.0                    # constant column: leave it as is
    return (X_train - mu) / sigma, (X_test - mu) / sigma


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    """cm[i, j] = number of samples of true class i predicted as class j."""
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> dict:
    """Accuracy + precision / recall / F1 per class, then macro-averaged.

    For class c:  TP = cm[c, c],  FP = column c minus TP,  FN = row c minus TP
        Precision = TP / (TP + FP)    Recall = TP / (TP + FN)
        F1 = 2 · P · R / (P + R)
    """
    cm = confusion_matrix(y_true, y_pred, k)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return {
        "Accuracy": tp.sum() / cm.sum(),
        "Precision": p.mean(),
        "Recall": r.mean(),
        "F1-score": f.mean(),
        "cm": cm,
        "per_class": {"Precision": p, "Recall": r, "F1-score": f},
    }


# ===========================================================================
# TP1 — k-NN
# ===========================================================================
def distances(X_test: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix (n_test × n_train).

    Uses ||a − b||² = ||a||² + ||b||² − 2·a·b, which gives the same result as
    the direct formula but never builds an n_test × n_train × d array, so it
    also works on wide data (e.g. 784 pixels).
    """
    sq = (X_test ** 2).sum(1)[:, None] + (X_train ** 2).sum(1)[None, :] - 2 * X_test @ X_train.T
    return np.sqrt(np.maximum(sq, 0.0))


def knn_predict(X_train, y_train, X_test, k: int, n_classes: int, D=None) -> np.ndarray:
    """For each test point: take the k nearest training points, majority vote.

    Tie between classes → the class of the nearest neighbour among the tied
    classes wins (same rule as TP1, extended to more than 2 classes).
    Pass D (the distance matrix) to reuse it when trying several k.
    """
    if D is None:
        D = distances(X_test, X_train)
    neighbours = np.argsort(D, axis=1)[:, :k]        # nearest first
    preds = []
    for row in neighbours:
        classes = y_train[row]
        votes = np.bincount(classes, minlength=n_classes)
        tied = np.flatnonzero(votes == votes.max())
        if len(tied) == 1:
            preds.append(tied[0])
        else:                                        # first neighbour in a tied class
            preds.append(next(c for c in classes if c in tied))
    return np.array(preds)


# ===========================================================================
# TP2 — Naive Bayes
#   Bayes:  P(c | x) ∝ P(c) · Π_j P(x_j | c)      ("naive": features independent)
#   We add logs instead of multiplying probabilities, to avoid underflow.
# ===========================================================================
class GaussianNB:
    """Numeric features: P(x_j | c) is a normal law N(mean_cj, var_cj)."""

    def fit(self, X, y, n_classes: int):
        self.prior = np.array([(y == c).mean() for c in range(n_classes)])
        self.mean = np.array([X[y == c].mean(axis=0) for c in range(n_classes)])
        self.var = np.array([X[y == c].var(axis=0) for c in range(n_classes)])
        self.var += 1e-9 * X.var(axis=0).max() + 1e-12   # avoid dividing by 0
        return self

    def log_likelihood(self, X):
        # log N(x | m, v) = −½ log(2πv) − (x − m)² / (2v), summed over features
        ll = -0.5 * np.log(2 * np.pi * self.var)[None, :, :] \
             - (X[:, None, :] - self.mean[None, :, :]) ** 2 / (2 * self.var[None, :, :])
        return ll.sum(axis=2)                               # n × K

    def predict(self, X):
        return np.argmax(np.log(self.prior) + self.log_likelihood(X), axis=1)


class CategoricalNB:
    """Nominal features: P(x_j = v | c) = (count(v, c) + 1) / (n_c + |values_j|).

    The +1 is Laplace smoothing: a value never seen with class c does not
    give a probability of 0 that would cancel the whole product.
    X holds integer codes (0 … m_j − 1) per column.
    """

    def fit(self, X, y, n_classes: int, n_values: list[int]):
        self.prior = np.array([(y == c).mean() for c in range(n_classes)])
        self.log_p = []                                      # one K × m_j table per feature
        for j, m in enumerate(n_values):
            counts = np.array([np.bincount(X[y == c, j], minlength=m) for c in range(n_classes)])
            self.log_p.append(np.log((counts + 1) / (counts.sum(axis=1, keepdims=True) + m)))
        return self

    def log_likelihood(self, X):
        return sum(table[:, X[:, j]].T for j, table in enumerate(self.log_p))   # n × K

    def predict(self, X):
        return np.argmax(np.log(self.prior) + self.log_likelihood(X), axis=1)


class MixedNB:
    """Gaussian for numeric columns + categorical for nominal ones.

    Thanks to the independence assumption the two log-likelihoods simply add.
    """

    def fit(self, X_num, X_cat, y, n_classes, n_values):
        self.g = GaussianNB().fit(X_num, y, n_classes) if X_num.shape[1] else None
        self.c = CategoricalNB().fit(X_cat, y, n_classes, n_values) if X_cat.shape[1] else None
        self.prior = np.array([(y == c).mean() for c in range(n_classes)])
        return self

    def predict(self, X_num, X_cat):
        score = np.log(self.prior)[None, :].repeat(max(len(X_num), len(X_cat)), 0)
        if self.g is not None:
            score = score + self.g.log_likelihood(X_num)
        if self.c is not None:
            score = score + self.c.log_likelihood(X_cat)
        return np.argmax(score, axis=1)


class MultinomialNB:
    """Word counts (TP2, SMS spam): P(word | c) = (count(word, c) + 1) / (words in c + V)."""

    def fit(self, X, y, n_classes: int):
        self.prior = np.array([(y == c).mean() for c in range(n_classes)])
        counts = np.array([np.asarray(X[y == c].sum(axis=0)).ravel() for c in range(n_classes)])
        self.log_p = np.log((counts + 1) / (counts.sum(axis=1, keepdims=True) + X.shape[1]))
        return self

    def predict(self, X):
        # log P(c) + Σ_words count · log P(word | c)   (matrix product, works on sparse X)
        return np.argmax(np.log(self.prior) + np.asarray(X @ self.log_p.T), axis=1)


# ===========================================================================
# TP3 — C4.5 decision tree
# ===========================================================================
def entropy(counts: np.ndarray) -> np.ndarray:
    """H = −Σ p_k log2 p_k. Works on one count vector or on many rows at once."""
    n = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, n, out=np.zeros_like(counts, dtype=float), where=n > 0)
    logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
    return -(p * logp).sum(axis=-1)


def best_split(X, y, n_classes: int, min_leaf: int = 2):
    """Best binary split  x_f <= t  by GAIN RATIO (C4.5).

        Gain      = H(S) − Σ |S_i|/|S| · H(S_i)
        SplitInfo = −Σ |S_i|/|S| · log2(|S_i|/|S|)
        GainRatio = Gain / SplitInfo

    Efficient version: sort each column once, then the class counts of the
    left part for EVERY threshold are a cumulative sum; all candidate
    thresholds are scored in one vectorised step. Thresholds are midpoints
    between consecutive distinct values. Each branch keeps >= min_leaf samples.

    Quinlan's rule (original C4.5): gain ratio favours splits that cut off
    only a few examples, so only attributes whose gain is at least the
    average gain are allowed to compete on gain ratio.
    Returns (gain_ratio, feature, threshold) or None.
    """
    n = len(y)
    H = entropy(np.bincount(y, minlength=n_classes))
    onehot = np.eye(n_classes, dtype=int)[y]
    candidates = []                                        # (gain, gain_ratio, feature, threshold)
    n_left = np.arange(1, n)[:, None]                      # size of the left part for cut i
    w = n_left / n
    size_ok = (n_left >= min_leaf) & (n - n_left >= min_leaf)
    # constant columns can't split (frequent in images: always-white pixels)
    feats = np.flatnonzero(X.max(axis=0) > X.min(axis=0))
    # all columns of a block at once: same maths as one column, one more axis
    block = max(1, 4_000_000 // max(1, n * n_classes))
    for s0 in range(0, len(feats), block):
        fs = feats[s0:s0 + block]
        order = np.argsort(X[:, fs], axis=0, kind="mergesort")       # n × F
        x = np.take_along_axis(X[:, fs], order, axis=0)
        left = np.cumsum(onehot[order], axis=0)[:-1]                   # (n−1) × F × k
        right = left[-1] + onehot[order[-1]] - left
        valid = (x[1:] != x[:-1]) & size_ok
        gain = H - w * entropy(left) - (1 - w) * entropy(right)
        # C4.5 picks the threshold by information gain, then compares
        # attributes by gain ratio.
        gain = np.where(valid, gain, -1.0)
        best = np.argmax(gain, axis=0)
        for j, f in enumerate(fs):
            i = int(best[j])
            g = gain[i, j]
            if g <= 0:
                continue
            wi = w[i, 0]
            split_info = -(wi * np.log2(wi) + (1 - wi) * np.log2(1 - wi))
            candidates.append((g, g / split_info, int(f), (x[i, j] + x[i + 1, j]) / 2))
    if not candidates:
        return None
    mean_gain = np.mean([c[0] for c in candidates])
    _, ratio, f, t = max((c for c in candidates if c[0] >= mean_gain - 1e-12), key=lambda c: c[1])
    return ratio, f, t


# Pessimistic error (C4.5): upper bound of the error rate at confidence CF.
CF, Z = 0.25, 0.69          # confidence factor 25 % → normal deviate z ≈ 0.69


def pessimistic_errors(n: int, e: int) -> float:
    if e == 0:
        return n * (1 - CF ** (1 / n))
    f = e / n
    u = (f + Z ** 2 / (2 * n) + Z * np.sqrt(f / n - f ** 2 / n + Z ** 2 / (4 * n ** 2))) / (1 + Z ** 2 / n)
    return n * u


class C45:
    """A node is a dict: leaves have 'class'; inner nodes add 'feature',
    'threshold', 'left' (x <= t) and 'right' (x > t)."""

    def __init__(self, n_classes: int, min_leaf: int = 2, max_depth: int = 20, prune: bool = True):
        self.k, self.min_leaf, self.max_depth, self.prune_tree = n_classes, min_leaf, max_depth, prune

    def fit(self, X, y):
        self.root = self._build(X, y, depth=0)
        self.leaves_before = self.count_leaves(self.root)
        if self.prune_tree:
            self.root = self._prune(self.root)
        return self

    def _build(self, X, y, depth):
        counts = np.bincount(y, minlength=self.k)
        node = {"class": int(counts.argmax()), "n": len(y), "errors": int(len(y) - counts.max())}
        if node["errors"] == 0 or depth >= self.max_depth:
            return node                                          # pure or too deep: leaf
        split = best_split(X, y, self.k, self.min_leaf)
        if split is None:
            return node                                          # no useful split: leaf
        _, f, t = split
        go_left = X[:, f] <= t
        node.update(feature=int(f), threshold=float(t),
                    left=self._build(X[go_left], y[go_left], depth + 1),
                    right=self._build(X[~go_left], y[~go_left], depth + 1))
        return node

    def _subtree_errors(self, node):
        if "feature" not in node:
            return pessimistic_errors(node["n"], node["errors"])
        return self._subtree_errors(node["left"]) + self._subtree_errors(node["right"])

    def _prune(self, node):
        """Bottom-up: replace a subtree by a leaf when the leaf's pessimistic
        error is not worse than the subtree's."""
        if "feature" not in node:
            return node
        node["left"], node["right"] = self._prune(node["left"]), self._prune(node["right"])
        if pessimistic_errors(node["n"], node["errors"]) <= self._subtree_errors(node):
            return {key: node[key] for key in ("class", "n", "errors")}
        return node

    def predict(self, X):
        preds = []
        for x in X:
            node = self.root
            while "feature" in node:
                node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
            preds.append(node["class"])
        return np.array(preds)

    @staticmethod
    def count_leaves(node) -> int:
        return 1 if "feature" not in node else C45.count_leaves(node["left"]) + C45.count_leaves(node["right"])

    def to_text(self, feature_names, class_names) -> str:
        lines = []

        def walk(node, indent):
            if "feature" not in node:
                lines.append(f"{indent}→ {class_names[node['class']]}  ({node['n']} ex., {node['errors']} erreurs)")
                return
            name, t = feature_names[node["feature"]], node["threshold"]
            lines.append(f"{indent}{name} <= {t:.3g}")
            walk(node["left"], indent + "│   ")
            lines.append(f"{indent}{name} > {t:.3g}")
            walk(node["right"], indent + "│   ")

        walk(self.root, "")
        return "\n".join(lines)


# ===========================================================================
# TP4 — Linear regression (ordinary least squares)
# ===========================================================================
def ols_simple(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Y = aX + b.   a = cov(X, Y) / var(X),   b = mean(Y) − a · mean(X)."""
    a = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    return float(a), float(y.mean() - a * x.mean())


def ols_multiple(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Y = b0 + b1·X1 + … + bn·Xn.   β = (XᵀX)⁻¹ Xᵀy with a column of 1s for b0.

    lstsq solves the same normal equations but stays stable when XᵀX is
    nearly singular (strongly correlated variables).
    """
    A = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(beta[0]), beta[1:]


def regression_metrics(y: np.ndarray, y_hat: np.ndarray) -> dict:
    """MAE, MSE, RMSE and R² = 1 − SS_res / SS_tot."""
    err = y - y_hat
    mse = float(np.mean(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"MAE": float(np.mean(np.abs(err))), "MSE": mse, "RMSE": mse ** 0.5,
            "R²": 1 - float(np.sum(err ** 2)) / ss_tot if ss_tot > 0 else 0.0}
