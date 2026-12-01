"""TP3 — C4.5 decision tree (gain ratio + pessimistic pruning).

CART is not here: the app uses scikit-learn's version, as in the TP.
"""

import math

import numpy as np


def entropy(counts: np.ndarray) -> np.ndarray:
    """H = -Σ p_k log2 p_k.

    `counts` is one vector of class counts, or a 2-D array with one count
    vector per row (then one entropy per row is returned).
    """
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=-1, keepdims=True)
    probabilities = np.divide(
        counts, totals, out=np.zeros_like(counts), where=totals > 0
    )
    # 0 · log2(0) is taken as 0
    log_probabilities = np.log2(
        probabilities, out=np.zeros_like(probabilities), where=probabilities > 0
    )
    entropy_terms = probabilities * log_probabilities
    return -entropy_terms.sum(axis=-1)


def best_split(X, y, n_classes: int, min_leaf: int = 2):
    """Find the best binary split  x_f <= t  using the GAIN RATIO (C4.5).

        Gain      = H(S) - Σ |S_i|/|S| · H(S_i)
        SplitInfo = -Σ |S_i|/|S| · log2(|S_i|/|S|)
        GainRatio = Gain / SplitInfo

    For each feature, the threshold is chosen by information gain. Then
    Quinlan's rule: only features whose gain is at least the average gain
    compete on gain ratio (gain ratio alone favours tiny branches).

    Returns (gain_ratio, feature, threshold), or None if no split helps.
    """
    n = len(y)
    if n < 2 * min_leaf:
        return None
    parent_counts = np.bincount(y, minlength=n_classes)
    parent_entropy = entropy(parent_counts)
    onehot = np.eye(n_classes, dtype=int)[y]  # row i = class of sample i as 0/1

    # Cut i puts the first i+1 sorted samples on the left (i = 0 … n-2)
    n_left = np.arange(1, n)
    w_left = n_left / n
    big_enough = (n_left >= min_leaf) & (n - n_left >= min_leaf)

    candidates = []  # (gain, gain_ratio, feature, threshold)
    for f in range(X.shape[1]):
        column = X[:, f]
        if column.max() == column.min():
            continue  # constant column: cannot split (common in images)

        # 1. Sort the samples by this feature
        order = np.argsort(column, kind="mergesort")
        x_sorted = column[order]

        # 2. Class counts on the left of every cut = running sum; right = total - left
        left_counts = np.cumsum(onehot[order], axis=0)[:-1]
        right_counts = onehot.sum(axis=0) - left_counts

        # 3. Information gain of every cut
        left_contribution = w_left * entropy(left_counts)
        right_contribution = (1 - w_left) * entropy(right_counts)
        gain = parent_entropy - left_contribution - right_contribution

        # 4. A cut is valid only between two different values, with big enough branches
        valid = (x_sorted[1:] != x_sorted[:-1]) & big_enough
        gain = np.where(valid, gain, -1.0)

        # 5. Keep the best cut of this feature
        i = int(np.argmax(gain))
        if gain[i] <= 0:
            continue
        left_fraction = w_left[i]
        right_fraction = 1 - left_fraction
        left_term = left_fraction * np.log2(left_fraction)
        right_term = right_fraction * np.log2(right_fraction)
        split_info = -(left_term + right_term)
        gain_ratio = gain[i] / split_info
        threshold = (x_sorted[i] + x_sorted[i + 1]) / 2  # midpoint between two values
        candidates.append((gain[i], gain_ratio, f, threshold))

    if not candidates:
        return None

    # Quinlan's filter, then the highest gain ratio wins
    mean_gain = np.mean([c[0] for c in candidates])
    allowed = [c for c in candidates if c[0] >= mean_gain - 1e-12]
    _, ratio, feature, threshold = max(allowed, key=lambda c: c[1])
    return ratio, feature, threshold


# Pessimistic error (C4.5 pruning): upper bound of the error rate at confidence CF.
CF = 0.25  # confidence factor 25 %
Z = 0.69  # value of the normal law that matches CF = 25 %


def pessimistic_errors(n, e):
    """Pessimistic number of errors of a leaf with n examples and e errors."""
    if e == 0:
        return n * (1 - CF ** (1 / n))  # special formula when no error
    observed_rate = e / n
    adjustment = Z**2 / (2 * n)
    uncertainty = observed_rate / n - observed_rate**2 / n + Z**2 / (4 * n**2)
    margin = Z * math.sqrt(uncertainty)
    denominator = 1 + Z**2 / n
    upper_error_rate = (observed_rate + adjustment + margin) / denominator
    return n * upper_error_rate


class C45:
    """A node is a dict.
    Leaf:        {"class", "n", "errors"}
    Inner node:  same + "feature", "threshold", "left" (x <= t), "right" (x > t)."""

    def __init__(self, n_classes, min_leaf=2, max_depth=20, prune=True):
        self.k = n_classes
        self.min_leaf = min_leaf
        self.max_depth = max_depth
        self.prune_tree = prune

    def fit(self, X, y):
        self.root = self.build(X, y, depth=0)  # grow the full tree
        self.leaves_before = self.count_leaves(self.root)
        if self.prune_tree:
            self.root = self.prune(self.root)  # then cut useless branches
        return self

    def build(self, X, y, depth):
        counts = np.bincount(y, minlength=self.k)  # how many of each class here
        node = {
            "class": int(np.argmax(counts)),  # majority class
            "n": len(y),  # number of examples
            "errors": int(len(y) - counts.max()),
        }  # examples not in the majority class
        if node["errors"] == 0 or depth >= self.max_depth:
            return node  # pure or too deep → leaf
        split = best_split(X, y, self.k, self.min_leaf)
        if split is None:
            return node  # no useful question → leaf
        _, f, t = split
        go_left = X[:, f] <= t  # rows answering "yes"
        node["feature"] = int(f)
        node["threshold"] = float(t)
        node["left"] = self.build(X[go_left], y[go_left], depth + 1)  # recursion on "yes"
        node["right"] = self.build(X[~go_left], y[~go_left], depth + 1)  # recursion on "no"
        return node

    def subtree_errors(self, node):
        """Sum of the pessimistic errors of all the leaves under this node."""
        if "feature" not in node:
            return pessimistic_errors(node["n"], node["errors"])
        return self.subtree_errors(node["left"]) + self.subtree_errors(node["right"])

    def prune(self, node):
        """Bottom-up: replace a subtree by a leaf if the leaf is not worse."""
        if "feature" not in node:
            return node  # already a leaf
        node["left"] = self.prune(node["left"])  # prune the children first
        node["right"] = self.prune(node["right"])
        as_leaf = pessimistic_errors(node["n"], node["errors"])
        if as_leaf <= self.subtree_errors(node):
            return {"class": node["class"], "n": node["n"], "errors": node["errors"]}
        return node

    def predict(self, X):
        predictions = []
        for x in X:
            node = self.root
            while "feature" in node:  # go down until a leaf
                if x[node["feature"]] <= node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]
            predictions.append(node["class"])
        return np.array(predictions)

    @staticmethod
    def count_leaves(node):
        if "feature" not in node:
            return 1
        return C45.count_leaves(node["left"]) + C45.count_leaves(node["right"])

    def to_text(self, feature_names, class_names):
        """The tree as indented text."""
        lines = []

        def walk(node, indent):
            if "feature" not in node:
                lines.append(
                    f"{indent}→ {class_names[node['class']]}  ({node['n']} ex., {node['errors']} erreurs)"
                )
                return
            name, t = feature_names[node["feature"]], node["threshold"]
            lines.append(f"{indent}{name} <= {t:.3g}")
            walk(node["left"], indent + "│   ")
            lines.append(f"{indent}{name} > {t:.3g}")
            walk(node["right"], indent + "│   ")

        walk(self.root, "")
        return "\n".join(lines)
