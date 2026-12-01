"""Clustering — K-Means with k-means++ initialisation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClusterResult:
    """Output of a clustering run: labels, centers, inertia and iteration count."""

    labels: np.ndarray
    centers: np.ndarray
    inertia: float
    n_iter: int


def _seed_rng(random_state: int | None) -> np.random.Generator:
    """Create a seeded random generator so runs are reproducible."""
    return np.random.default_rng(random_state)


def kmeans(
    X: np.ndarray,
    k: int,
    *,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int | None = 42,
) -> ClusterResult:
    """K-Means with k-means++ initialisation."""
    rng = _seed_rng(random_state)
    n = X.shape[0]

    # k-means++ init: pick far-apart starting centers for faster, more stable convergence
    idx0 = int(rng.integers(n))
    centers = [X[idx0]]
    for _ in range(1, k):
        current_centers = np.array(centers)
        distances = np.linalg.norm(X[:, None, :] - current_centers[None, :, :], axis=2)
        nearest_squared_distances = np.min(distances ** 2, axis=1)
        total_distance = nearest_squared_distances.sum()
        if total_distance > 0:
            probabilities = nearest_squared_distances / total_distance
        else:
            probabilities = np.full(n, 1 / n)
        next_center = rng.choice(n, p=probabilities)
        centers.append(X[next_center])
    centers = np.array(centers, dtype=float)

    labels = np.zeros(n, dtype=int)
    for it in range(max_iter):
        # Assignment step: each point joins its nearest center
        dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)

        # Update step: move each center to the mean of its points (keep it if the cluster is empty)
        updated_centers = []
        for cluster_index in range(k):
            members = X[new_labels == cluster_index]
            if len(members) > 0:
                center = members.mean(axis=0)
            else:
                center = centers[cluster_index]
            updated_centers.append(center)
        new_centers = np.array(updated_centers)

        shift = np.linalg.norm(new_centers - centers)
        centers = new_centers
        labels = new_labels
        # Stop once the centers barely move
        if shift < tol:
            break

    assigned_centers = centers[labels]
    differences = X - assigned_centers
    inertia = float(np.sum(differences ** 2))
    return ClusterResult(labels=labels, centers=centers, inertia=inertia, n_iter=it + 1)
