"""Cluster model for k-SemStamp: fit on a training corpus, then frozen.

Cosine geometry follows the official code: a sentence is assigned to the
centroid with the smallest cosine distance (1 - cosine similarity), and the
margin test compares the gap between the two nearest centroids.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cosine_distance(embeddings: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """[n, k] matrix of 1 - cosine similarity."""
    return 1.0 - _unit(np.asarray(embeddings, dtype=np.float64)) @ _unit(np.asarray(centers, dtype=np.float64)).T


def fit_kmeans(embeddings: np.ndarray, k: int = 8, seed: int = 0, n_init: int = 10) -> np.ndarray:
    """Spherical k-means on a *training* corpus. Returns centroids [k, dim]."""
    from sklearn.cluster import KMeans

    emb = _unit(np.asarray(embeddings, dtype=np.float64))
    if len(emb) < k:
        raise ValueError("need at least k training embeddings")
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(emb)
    return _unit(km.cluster_centers_).astype(np.float32)


def save_centers(centers: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(centers, dtype=np.float32))


def load_centers(path: str | Path) -> np.ndarray:
    """Load centroids from .npy or from an official torch .pt tensor."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path)
    import torch

    obj = torch.load(path, map_location="cpu")
    return np.asarray(obj.detach().cpu().numpy() if hasattr(obj, "detach") else obj, dtype=np.float32)
