"""Clustering — K-Medoids (PAM-style greedy swap): the centers are real data points."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import pairwise_distances

from .kmeans import ClusterResult, _seed_rng


def kmedoids(
    X: np.ndarray,
    k: int,
    *,
    max_iter: int = 300,
    random_state: int | None = 42,
) -> ClusterResult:
    """K-Medoids (PAM-style greedy swap, Euclidean); medoids are real data points."""
    rng = _seed_rng(random_state)
    n = X.shape[0]

    # Pre-compute the nxn distance matrix; pairwise_distances avoids the nxnxd
    # temporary array, so wide data (e.g. 784 pixels) still fits in RAM.
    D = pairwise_distances(X, metric="euclidean")

    # Initialise medoids far apart (k-medoids++ style)
    medoid_idx = [int(rng.integers(n))]
    for _ in range(1, k):
        d_to_nearest = np.min(D[:, medoid_idx], axis=1)
        total_distance = d_to_nearest.sum()
        if total_distance > 0:
            probabilities = d_to_nearest / total_distance
        else:
            probabilities = np.full(n, 1 / n)
        next_medoid = rng.choice(n, p=probabilities)
        medoid_idx.append(int(next_medoid))
    medoid_idx = np.array(medoid_idx, dtype=int)

    def _cost(idx):
        """Total distance from every point to its nearest medoid."""
        nearest_distances = np.min(D[:, idx], axis=1)
        return float(nearest_distances.sum())

    cost = _cost(medoid_idx)
    labels = np.argmin(D[:, medoid_idx], axis=1)

    for it in range(max_iter):
        improved = False
        # For each cluster, try swapping its medoid for the most central point of that cluster
        for j in range(k):
            cluster_pts = np.where(labels == j)[0]
            if cluster_pts.size == 0:
                continue
            member_distances = D[np.ix_(cluster_pts, cluster_pts)]
            total_distances = member_distances.sum(axis=1)
            closest_member = int(np.argmin(total_distances))
            best = cluster_pts[closest_member]
            if best != medoid_idx[j]:
                trial = medoid_idx.copy()
                trial[j] = best
                trial_cost = _cost(trial)
                # Keep the swap only if it lowers the total cost
                if trial_cost + 1e-9 < cost:
                    medoid_idx = trial
                    cost = trial_cost
                    labels = np.argmin(D[:, medoid_idx], axis=1)
                    improved = True
        if not improved:
            break

    # Inertia uses squared distances so it is comparable with K-Means
    centers = X[medoid_idx]
    nearest_distances = np.min(D[:, medoid_idx], axis=1)
    inertia = float(np.sum(nearest_distances ** 2))
    return ClusterResult(labels=labels, centers=centers, inertia=inertia, n_iter=it + 1)
