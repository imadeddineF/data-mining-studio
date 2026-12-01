"""TP3 — C4.5 decision tree (gain ratio + pessimistic pruning).

CART is not here: the app uses scikit-learn's version, as in the TP.
"""

import math

import numpy as np


def entropy(counts):
    """H = - sum of p_k × log2(p_k), with p_k = count_k / total."""
    total = sum(counts)
    if total == 0:
        return 0.0
    h = 0.0
    for count in counts:
        if count > 0:                          # 0 × log(0) is taken as 0
            p = count / total
            h -= p * math.log2(p)
    return h


def best_split(X, y, n_classes, min_leaf=2):
    """Find the best question  "x_f <= t ?"  with the GAIN RATIO (C4.5).

        Gain      = H(S) - |S_left|/|S| × H(S_left) - |S_right|/|S| × H(S_right)
        SplitInfo = - w × log2(w) - (1-w) × log2(1-w)     with w = |S_left| / |S|
        GainRatio = Gain / SplitInfo

    For each variable: sort the rows by value, then move the cut one row at a
    time, so the class counts of the left part are updated by +1 (fast).
    The threshold is the middle between two different consecutive values.
    Rule of Quinlan: only variables whose gain is >= the average gain are
    compared by gain ratio.
    Returns (gain_ratio, feature, threshold) or None.
    """
    n = len(y)
    H = entropy(np.bincount(y, minlength=n_classes))      # entropy of the node
    candidates = []                                       # (gain, gain_ratio, feature, threshold)

    for f in range(X.shape[1]):                           # try every variable
        values = X[:, f]
        if values.min() == values.max():
            continue                                      # constant column: cannot split
        order = np.argsort(values)                        # rows sorted by this variable
        xs, ys = values[order], y[order]

        left = [0] * n_classes                            # class counts on the left
        right = list(np.bincount(y, minlength=n_classes)) # class counts on the right (all at start)
        best_gain, best_i = -1.0, None
        for i in range(n - 1):                            # cut between row i and row i+1
            left[ys[i]] += 1                              # row i moves from right to left
            right[ys[i]] -= 1
            n_left = i + 1
            n_right = n - n_left
            if xs[i] == xs[i + 1]:
                continue                                  # same value: no threshold here
            if n_left < min_leaf or n_right < min_leaf:
                continue                                  # a branch would be too small
            gain = H - n_left / n * entropy(left) - n_right / n * entropy(right)
            if gain > best_gain:
                best_gain, best_i = gain, i               # best threshold for this variable

        if best_i is None or best_gain <= 0:
            continue
        w = (best_i + 1) / n                              # share of rows going left
        split_info = -(w * math.log2(w) + (1 - w) * math.log2(1 - w))
        threshold = (xs[best_i] + xs[best_i + 1]) / 2     # middle of the two values
        candidates.append((best_gain, best_gain / split_info, f, threshold))

    if not candidates:
        return None
    mean_gain = np.mean([c[0] for c in candidates])       # average gain of all variables
    good = [c for c in candidates if c[0] >= mean_gain - 1e-12]   # Quinlan's filter
    gain, ratio, f, t = max(good, key=lambda c: c[1])     # highest gain ratio wins
    return ratio, f, t


# Pessimistic error (C4.5 pruning): upper bound of the error rate at confidence CF.
CF = 0.25          # confidence factor 25 %
Z = 0.69           # value of the normal law that matches CF = 25 %


def pessimistic_errors(n, e):
    """Pessimistic number of errors of a leaf with n examples and e errors."""
    if e == 0:
        return n * (1 - CF ** (1 / n))                    # special formula when no error
    f = e / n                                             # observed error rate
    upper = (f + Z ** 2 / (2 * n)
             + Z * math.sqrt(f / n - f ** 2 / n + Z ** 2 / (4 * n ** 2))) / (1 + Z ** 2 / n)
    return n * upper                                      # rate → number of errors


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
        self.root = self.build(X, y, depth=0)             # grow the full tree
        self.leaves_before = self.count_leaves(self.root)
        if self.prune_tree:
            self.root = self.prune(self.root)             # then cut useless branches
        return self

    def build(self, X, y, depth):
        counts = np.bincount(y, minlength=self.k)         # how many of each class here
        node = {"class": int(np.argmax(counts)),          # majority class
                "n": len(y),                              # number of examples
                "errors": int(len(y) - counts.max())}     # examples not in the majority class
        if node["errors"] == 0 or depth >= self.max_depth:
            return node                                   # pure or too deep → leaf
        split = best_split(X, y, self.k, self.min_leaf)
        if split is None:
            return node                                   # no useful question → leaf
        _, f, t = split
        go_left = X[:, f] <= t                            # rows answering "yes"
        node["feature"] = int(f)
        node["threshold"] = float(t)
        node["left"] = self.build(X[go_left], y[go_left], depth + 1)     # recursion on "yes"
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
            return node                                   # already a leaf
        node["left"] = self.prune(node["left"])           # prune the children first
        node["right"] = self.prune(node["right"])
        as_leaf = pessimistic_errors(node["n"], node["errors"])
        if as_leaf <= self.subtree_errors(node):
            return {"class": node["class"], "n": node["n"], "errors": node["errors"]}
        return node

    def predict(self, X):
        predictions = []
        for x in X:
            node = self.root
            while "feature" in node:                      # go down until a leaf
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
                lines.append(f"{indent}→ {class_names[node['class']]}  ({node['n']} ex., {node['errors']} erreurs)")
                return
            name, t = feature_names[node["feature"]], node["threshold"]
            lines.append(f"{indent}{name} <= {t:.3g}")
            walk(node["left"], indent + "│   ")
            lines.append(f"{indent}{name} > {t:.3g}")
            walk(node["right"], indent + "│   ")

        walk(self.root, "")
        return "\n".join(lines)
