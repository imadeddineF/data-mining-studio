"""TP2 — Naive Bayes.

Bayes rule:  P(c | x) ∝ P(c) · Π_j P(x_j | c)    ("naive" = features independent)
We add logarithms instead of multiplying probabilities, so tiny numbers
do not round down to 0 (underflow).
"""

import numpy as np


def class_priors(y, n_classes: int) -> np.ndarray:
    """P(c) = share of training samples in class c."""
    return np.array([(y == c).mean() for c in range(n_classes)])


class GaussianNB:
    """Numeric features: P(x_j | c) follows a normal law N(mean_cj, var_cj)."""

    def fit(self, X, y, n_classes: int):
        """Learn the prior, and the mean and variance of each feature in each class."""
        self.prior = class_priors(y, n_classes)
        self.mean = np.array([X[y == c].mean(axis=0) for c in range(n_classes)])  # K x d
        self.var = np.array([X[y == c].var(axis=0) for c in range(n_classes)])  # K x d
        self.var += 1e-9 * X.var(axis=0).max() + 1e-12  # avoid dividing by 0
        return self

    def log_likelihood(self, X):
        """Return log P(x | c) for every sample and class, shape (n, K)."""
        n_classes = len(self.prior)
        result = np.zeros((len(X), n_classes))
        for c in range(n_classes):
            mean, var = self.mean[c], self.var[c]
            # log N(x | m, v) = -½ log(2πv) - (x - m)² / (2v), summed over features
            log_density = -0.5 * np.log(2 * np.pi * var) - (X - mean) ** 2 / (2 * var)
            result[:, c] = log_density.sum(axis=1)
        return result

    def predict(self, X):
        """Pick the class with the highest log P(c) + log P(x | c)."""
        scores = np.log(self.prior) + self.log_likelihood(X)
        return np.argmax(scores, axis=1)


class CategoricalNB:
    """Nominal features: P(x_j = v | c) = (count(v, c) + 1) / (n_c + number of values).

    The +1 is Laplace smoothing: a value never seen with class c does not get
    probability 0, which would cancel the whole product.
    X holds integer codes 0 … m_j - 1 in each column.
    """

    def fit(self, X, y, n_classes: int, n_values: list[int]):
        """For each feature, build a table of smoothed log P(value | class)."""
        self.prior = class_priors(y, n_classes)
        self.log_p = []  # one table of shape (K, m_j) per feature
        for j, m in enumerate(n_values):
            counts = np.array([np.bincount(X[y == c, j], minlength=m) for c in range(n_classes)])
            totals = counts.sum(axis=1, keepdims=True)
            self.log_p.append(np.log((counts + 1) / (totals + m)))
        return self

    def log_likelihood(self, X):
        """Sum, over features, the log-probability of each sample's value; shape (n, K)."""
        result = np.zeros((len(X), len(self.prior)))
        for j, table in enumerate(self.log_p):
            values = X[:, j]  # the value of feature j for every sample
            result += table[:, values].T  # look up log P(value | c) for every class
        return result

    def predict(self, X):
        """Pick the class with the highest log P(c) + log P(x | c)."""
        scores = np.log(self.prior) + self.log_likelihood(X)
        return np.argmax(scores, axis=1)


class MixedNB:
    """Gaussian for numeric columns + categorical for nominal columns.

    Features are assumed independent, so the two log-likelihoods simply add up.
    """

    def fit(self, X_num, X_cat, y, n_classes, n_values):
        """Fit one sub-model per column type (skipped when there are no such columns)."""
        self.g = GaussianNB().fit(X_num, y, n_classes) if X_num.shape[1] else None
        self.c = CategoricalNB().fit(X_cat, y, n_classes, n_values) if X_cat.shape[1] else None
        self.prior = class_priors(y, n_classes)
        return self

    def predict(self, X_num, X_cat):
        """Start from log P(c), add each sub-model's log-likelihood, take the best class."""
        n = max(len(X_num), len(X_cat))
        scores = np.tile(np.log(self.prior), (n, 1))  # same prior on every row
        if self.g is not None:
            scores = scores + self.g.log_likelihood(X_num)
        if self.c is not None:
            scores = scores + self.c.log_likelihood(X_cat)
        return np.argmax(scores, axis=1)


class MultinomialNB:
    """Word counts (SMS spam): P(word | c) = (count(word, c) + 1) / (words in c + V)."""

    def fit(self, X, y, n_classes: int):
        """Count how often each word appears in each class, then smooth with +1."""
        self.prior = class_priors(y, n_classes)
        vocab_size = X.shape[1]
        counts = np.array([np.asarray(X[y == c].sum(axis=0)).ravel() for c in range(n_classes)])
        totals = counts.sum(axis=1, keepdims=True)
        self.log_p = np.log((counts + 1) / (totals + vocab_size))  # K x V
        return self

    def predict(self, X):
        """Score = log P(c) + Σ_words count · log P(word | c); pick the best class."""
        # The sum over words is a matrix product (also works when X is sparse)
        word_scores = np.asarray(X @ self.log_p.T)
        return np.argmax(np.log(self.prior) + word_scores, axis=1)
