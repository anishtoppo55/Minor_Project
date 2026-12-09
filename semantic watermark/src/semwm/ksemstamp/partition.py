"""k-SemStamp partition (ACL Findings 2024).

State = nearest cluster (cosine distance). The previous cluster seeds a
permutation of the k clusters and the first int(k * lmbd) are valid. The margin
requires the second-nearest centroid to be at least `margin` farther than the
nearest one (official `kmeans_reject_overlap`).

Same deviation as SemStamp: the permutation uses numpy's default_rng, not the
CUDA torch generator used upstream, and `secret_key` replaces the public hash key.
"""

from __future__ import annotations

import numpy as np

from ..common.config import OFFICIAL_HASH_KEY, KSemStampConfig, key_to_int
from .clustering import cosine_distance


class KMeansPartition:
    name = "ksemstamp"

    def __init__(self, centers: np.ndarray, cfg: KSemStampConfig | None = None):
        self.cfg = cfg or KSemStampConfig()
        self.centers = np.asarray(centers, dtype=np.float64)
        if self.centers.shape[0] != self.cfg.k:
            raise ValueError(f"centers has {self.centers.shape[0]} rows but k={self.cfg.k}")
        self.n_states = self.cfg.k
        self.lmbd = self.cfg.lmbd
        self._hash_key = key_to_int(self.cfg.secret_key, OFFICIAL_HASH_KEY)
        self._valid_cache: dict[int, frozenset[int]] = {}

    def states(self, embeddings: np.ndarray) -> np.ndarray:
        return cosine_distance(embeddings, self.centers).argmin(axis=1).astype(np.int64)

    def margin_ok(self, embeddings: np.ndarray) -> np.ndarray:
        dist = np.sort(cosine_distance(embeddings, self.centers), axis=1)
        return (dist[:, 1] - dist[:, 0]) > self.cfg.margin

    def valid_states(self, previous_state: int) -> frozenset[int]:
        previous_state = int(previous_state)
        cached = self._valid_cache.get(previous_state)
        if cached is None:
            rng = np.random.default_rng([self._hash_key, previous_state])
            n_valid = int(self.n_states * self.lmbd)
            cached = frozenset(int(x) for x in rng.permutation(self.n_states)[:n_valid])
            self._valid_cache[previous_state] = cached
        return cached
