"""SemStamp LSH partition (official SemStamp, NAACL 2024).

Faithful pieces (checked against the official source, commit 97db73d):
  * Hyperplane normals: numpy RandomState(1234).randn(n_bits, dim), the same
    draw as nearpy's RandomBinaryProjections used by the official code.
  * Signature: bit i is 1 when normals[i] . embedding > 0; the bit string is
    read as a binary integer (first hyperplane = most significant bit).
  * Valid set: the first int(2**n_bits * lmbd) entries of a permutation of the
    2**n_bits signatures seeded by the previous sentence's signature.
  * Margin: a candidate is kept only when min_i |cos(embedding, normals[i])| >= margin.

Documented deviations:
  * The official valid-set permutation uses torch.randperm on a CUDA generator.
    Here the permutation comes from numpy's default_rng seeded with
    (hash_key, previous signature). (The CUDA masks can be rebuilt on CPU; see
    the parent project's evaluate_semstamp.py.) Generator and
    detector agree with each other but NOT with released official watermarked
    text, so the official released data cannot be scored with this partition.
  * `secret_key` replaces the official public constants (hash key and
    hyperplane seed) when set. The official constants are public, so anyone
    can forge or remove that watermark.
"""

from __future__ import annotations

import numpy as np

from ..common.config import OFFICIAL_HASH_KEY, OFFICIAL_LSH_SEED, SemStampConfig, key_to_int


class LSHPartition:
    name = "semstamp"

    def __init__(self, dimension: int, cfg: SemStampConfig | None = None):
        self.cfg = cfg or SemStampConfig()
        self.dimension = int(dimension)
        self.n_bits = self.cfg.n_bits
        self.n_states = 2 ** self.n_bits
        self.lmbd = self.cfg.lmbd
        self._hash_key = key_to_int(self.cfg.secret_key, OFFICIAL_HASH_KEY)
        lsh_seed = key_to_int(self.cfg.secret_key, OFFICIAL_LSH_SEED) % (2 ** 32)
        self.normals = np.random.RandomState(lsh_seed).randn(self.n_bits, self.dimension)
        self._valid_cache: dict[int, frozenset[int]] = {}

    def states(self, embeddings: np.ndarray) -> np.ndarray:
        emb = np.asarray(embeddings, dtype=np.float64).reshape(-1, self.dimension)
        bits = (emb @ self.normals.T) > 0.0
        weights = 1 << np.arange(self.n_bits - 1, -1, -1)
        return (bits * weights).sum(axis=1).astype(np.int64)

    def margin_ok(self, embeddings: np.ndarray) -> np.ndarray:
        emb = np.asarray(embeddings, dtype=np.float64).reshape(-1, self.dimension)
        emb_norm = np.linalg.norm(emb, axis=1, keepdims=True)
        normal_norm = np.linalg.norm(self.normals, axis=1)[None, :]
        cos = np.abs(emb @ self.normals.T) / np.maximum(emb_norm * normal_norm, 1e-12)
        return cos.min(axis=1) >= self.cfg.margin

    def valid_states(self, previous_state: int) -> frozenset[int]:
        previous_state = int(previous_state)
        cached = self._valid_cache.get(previous_state)
        if cached is None:
            rng = np.random.default_rng([self._hash_key, previous_state])
            n_valid = int(self.n_states * self.lmbd)
            cached = frozenset(int(x) for x in rng.permutation(self.n_states)[:n_valid])
            self._valid_cache[previous_state] = cached
        return cached
