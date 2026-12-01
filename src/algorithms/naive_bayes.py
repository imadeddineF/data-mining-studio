"""TP2 — Naive Bayes.

Bayes:  P(c | x) ∝ P(c) × P(x1 | c) × P(x2 | c) × ...   (variables independent)
We add LOGS instead of multiplying, because multiplying many small
probabilities gives 0 on a computer:  log(a × b) = log a + log b
"""

import numpy as np


def class_priors(y, n_classes):
    """P(c) = (number of examples of class c) / (total number of examples)."""
    total_examples = len(y)
    priors = []
    for class_index in range(n_classes):
        class_count = np.sum(y == class_index)
        priors.append(class_count / total_examples)
    return np.array(priors)


class GaussianNB:
    """Numeric variables: P(x_j | c) follows a normal law with the mean and
    variance of variable j inside class c."""

    def fit(self, X, y, n_classes):
        self.k = n_classes
        self.prior = class_priors(y, n_classes)
        self.mean = np.zeros((n_classes, X.shape[1]))  # mean[c][j]
        self.var = np.zeros((n_classes, X.shape[1]))  # var[c][j]
        for c in range(n_classes):
            rows = X[y == c]  # examples of class c only
            self.mean[c] = rows.mean(axis=0)  # mean of each variable in class c
            self.var[c] = rows.var(axis=0)  # variance of each variable in class c
        self.var += 1e-9 * X.var(axis=0).max() + 1e-12  # tiny value: no variance = 0
        return self

    def log_likelihood(self, X):
        """score[i][c] = log P(x_i | c) = sum over j of log N(x_ij ; mean_cj, var_cj)."""
        score = np.zeros((len(X), self.k))
        for i in range(len(X)):  # every example
            for c in range(self.k):  # every class
                class_mean = self.mean[c]
                class_variance = self.var[c]
                # log of the normal density:  -½·log(2πv) - (x - m)² / (2v)
                normalization = -0.5 * np.log(2 * np.pi * class_variance)
                squared_deviation = (X[i] - class_mean) ** 2
                distance_penalty = squared_deviation / (2 * class_variance)
                log_density = normalization - distance_penalty
                score[i, c] = log_density.sum()  # sum over the variables
        return score

    def predict(self, X):
        score = np.log(self.prior) + self.log_likelihood(X)  # log P(c) + log P(x | c)
        return np.argmax(score, axis=1)  # class with the biggest score


class CategoricalNB:
    """Nominal variables: P(x_j = v | c) = (count(v in class c) + 1) / (n_c + number of values).

    The +1 is Laplace smoothing: a value never seen in class c does not get
    probability 0 (which would kill the whole product).
    X holds integer codes 0..m_j-1 in each column.
    """

    def fit(self, X, y, n_classes, n_values):
        self.k = n_classes
        self.prior = class_priors(y, n_classes)
        self.log_p = []  # one table per variable: log_p[j][c][v]
        for j, m in enumerate(n_values):  # variable j has m possible values
            table = np.zeros((n_classes, m))
            for c in range(n_classes):
                column = X[y == c, j]  # values of variable j in class c
                for v in range(m):
                    count = np.sum(column == v)  # how many times value v
                    smoothed_count = count + 1
                    smoothed_total = len(column) + m
                    table[c, v] = smoothed_count / smoothed_total
            self.log_p.append(np.log(table))
        return self

    def log_likelihood(self, X):
        """score[i][c] = sum over j of log P(x_ij | c)."""
        score = np.zeros((len(X), self.k))
        for i in range(len(X)):
            for c in range(self.k):
                for j, table in enumerate(self.log_p):
                    score[i, c] += table[c, X[i, j]]  # look up the probability of the value
        return score

    def predict(self, X):
        return np.argmax(np.log(self.prior) + self.log_likelihood(X), axis=1)


class MixedNB:
    """Gaussian for numeric columns + categorical for nominal columns.
    Because variables are independent, the two log scores simply add up."""

    def fit(self, X_num, X_cat, y, n_classes, n_values):
        self.prior = class_priors(y, n_classes)
        self.g = None
        if X_num.shape[1]:
            self.g = GaussianNB().fit(X_num, y, n_classes)

        self.c = None
        if X_cat.shape[1]:
            self.c = CategoricalNB().fit(X_cat, y, n_classes, n_values)
        return self

    def predict(self, X_num, X_cat):
        n = max(len(X_num), len(X_cat))
        score = np.tile(np.log(self.prior), (n, 1))  # start with log P(c) for every row
        if self.g is not None:
            score += self.g.log_likelihood(X_num)  # + numeric part
        if self.c is not None:
            score += self.c.log_likelihood(X_cat)  # + nominal part
        return np.argmax(score, axis=1)


class MultinomialNB:
    """Word counts (TP2, SMS spam).
    P(word | c) = (times the word appears in class c + 1) / (total words in c + vocabulary size)."""

    def fit(self, X, y, n_classes):
        self.prior = class_priors(y, n_classes)
        V = X.shape[1]  # vocabulary size
        self.log_p = np.zeros((n_classes, V))
        for c in range(n_classes):
            word_counts = np.asarray(X[y == c].sum(axis=0)).ravel()  # count of each word in c
            total = word_counts.sum()  # all words of class c
            smoothed_counts = word_counts + 1
            smoothed_total = total + V
            word_probabilities = smoothed_counts / smoothed_total
            self.log_p[c] = np.log(word_probabilities)
        return self

    def predict(self, X):
        predictions = []
        for i in range(X.shape[0]):
            x = X[i]
            x = (
                x.toarray().ravel() if hasattr(x, "toarray") else np.ravel(x)
            )  # word counts of SMS i
            # log P(c) + sum over words of  count(word) × log P(word | c)
            scores = [
                np.log(self.prior[c]) + np.sum(x * self.log_p[c]) for c in range(len(self.prior))
            ]
            predictions.append(int(np.argmax(scores)))
        return np.array(predictions)
