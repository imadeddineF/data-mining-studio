"""TP3 — C4.5 decision tree (gain ratio + pessimistic pruning).

CART is not here: the app uses scikit-learn's version, as in the TP.
"""

import numpy as np


# ---------- Entropy and best split ----------
def entropy(counts: np.ndarray) -> np.ndarray:
    """H = -Σ p_k log2 p_k.

    `counts` is one vector of class counts, or a 2-D array with one count
    vector per row (then one entropy per row is returned).
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, n, out=np.zeros_like(counts), where=n > 0)
    # 0 · log2(0) is taken as 0
    log_p = np.log2(p, out=np.zeros_like(p), where=p > 0)
    return -(p * log_p).sum(axis=-1)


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
    parent_entropy = entropy(np.bincount(y, minlength=n_classes))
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
        gain = parent_entropy - w_left * entropy(left_counts) - (1 - w_left) * entropy(right_counts)

        # 4. A cut is valid only between two different values, with big enough branches
        valid = (x_sorted[1:] != x_sorted[:-1]) & big_enough
        gain = np.where(valid, gain, -1.0)

        # 5. Keep the best cut of this feature
        i = int(np.argmax(gain))
        if gain[i] <= 0:
            continue
        w = w_left[i]
        split_info = -(w * np.log2(w) + (1 - w) * np.log2(1 - w))
        threshold = (x_sorted[i] + x_sorted[i + 1]) / 2  # midpoint between two values
        candidates.append((gain[i], gain[i] / split_info, f, threshold))

    if not candidates:
        return None

    # Quinlan's filter, then the highest gain ratio wins
    mean_gain = np.mean([c[0] for c in candidates])
    allowed = [c for c in candidates if c[0] >= mean_gain - 1e-12]
    _, ratio, feature, threshold = max(allowed, key=lambda c: c[1])
    return ratio, feature, threshold


# ---------- Pessimistic pruning ----------
# Upper bound of the error rate at confidence CF = 25 % (normal deviate z ≈ 0.69)
CF, Z = 0.25, 0.69


def pessimistic_errors(n: int, e: int) -> float:
    """Pessimistic number of errors for a leaf with n samples and e observed errors."""
    if e == 0:
        return n * (1 - CF ** (1 / n))
    f = e / n
    numerator = f + Z**2 / (2 * n) + Z * np.sqrt(f / n - f**2 / n + Z**2 / (4 * n**2))
    upper_rate = numerator / (1 + Z**2 / n)
    return n * upper_rate


# ---------- The tree ----------
class C45:
    """C4.5 tree. Each node is a dict.

    Leaf:        {'class', 'n', 'errors'}
    Inner node:  same keys + 'feature', 'threshold', 'left' (x <= t), 'right' (x > t)
    """

    def __init__(self, n_classes: int, min_leaf: int = 2, max_depth: int = 20, prune: bool = True):
        """Store the settings: number of classes, min samples per branch, max depth, pruning."""
        self.k = n_classes
        self.min_leaf = min_leaf
        self.max_depth = max_depth
        self.prune_tree = prune

    def fit(self, X, y):
        """Grow the full tree, remember its size, then prune it if asked."""
        self.root = self._build(X, y, depth=0)
        self.leaves_before = self.count_leaves(self.root)
        if self.prune_tree:
            self.root = self._prune(self.root)
        return self

    def _build(self, X, y, depth):
        """Split the data recursively until a node is pure, too deep or cannot be split."""
        counts = np.bincount(y, minlength=self.k)
        node = {"class": int(counts.argmax()), "n": len(y), "errors": int(len(y) - counts.max())}

        if node["errors"] == 0 or depth >= self.max_depth:
            return node  # pure or too deep: leaf
        split = best_split(X, y, self.k, self.min_leaf)
        if split is None:
            return node  # no useful split: leaf

        _, f, t = split
        go_left = X[:, f] <= t
        node["feature"] = int(f)
        node["threshold"] = float(t)
        node["left"] = self._build(X[go_left], y[go_left], depth + 1)
        node["right"] = self._build(X[~go_left], y[~go_left], depth + 1)
        return node

    def _subtree_errors(self, node):
        """Sum of the pessimistic errors of all leaves under this node."""
        if "feature" not in node:
            return pessimistic_errors(node["n"], node["errors"])
        return self._subtree_errors(node["left"]) + self._subtree_errors(node["right"])

    def _prune(self, node):
        """Bottom-up: replace a subtree by a leaf if the leaf is not pessimistically worse."""
        if "feature" not in node:
            return node
        node["left"] = self._prune(node["left"])
        node["right"] = self._prune(node["right"])
        if pessimistic_errors(node["n"], node["errors"]) <= self._subtree_errors(node):
            return {"class": node["class"], "n": node["n"], "errors": node["errors"]}
        return node

    def predict(self, X):
        """Walk each sample from the root down to a leaf and return the leaf's class."""
        predictions = []
        for x in X:
            node = self.root
            while "feature" in node:
                if x[node["feature"]] <= node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]
            predictions.append(node["class"])
        return np.array(predictions)

    @staticmethod
    def count_leaves(node) -> int:
        """Number of leaves under a node."""
        if "feature" not in node:
            return 1
        return C45.count_leaves(node["left"]) + C45.count_leaves(node["right"])

    def to_text(self, feature_names, class_names) -> str:
        """Readable text drawing of the tree, one condition per line."""
        lines = []

        def walk(node, indent):
            if "feature" not in node:
                label = class_names[node["class"]]
                lines.append(f"{indent}→ {label}  ({node['n']} ex., {node['errors']} erreurs)")
                return
            name, t = feature_names[node["feature"]], node["threshold"]
            lines.append(f"{indent}{name} <= {t:.3g}")
            walk(node["left"], indent + "│   ")
            lines.append(f"{indent}{name} > {t:.3g}")
            walk(node["right"], indent + "│   ")

        walk(self.root, "")
        return "\n".join(lines)
