"""Sentence encoders.

`SentenceEncoder` wraps a SentenceTransformer checkpoint (the watermark encoder
is AbeHou/SemStamp-c4-sbert). Embeddings are cached per sentence string so that
repeated detection over attacked variants does not re-encode unchanged sentences.
`HashingEncoder` is a deterministic stand-in used only by unit tests.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np


class SentenceEncoder:
    def __init__(self, path: str, device: str | None = None, batch_size: int = 32, cache: bool = True):
        import torch
        from sentence_transformers import SentenceTransformer

        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.path = str(path)
        self.model = SentenceTransformer(self.path, device=device)
        self.model.eval()
        self.batch_size = batch_size
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dimension = int(get_dim())
        self._cache: dict[str, np.ndarray] | None = {} if cache else None

    def info(self) -> dict:
        return {"path": self.path, "dimension": self.dimension, "device": self.device}

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        """Return float32 array [n, dimension]; empty or non-string input raises."""
        sentences = list(sentences)
        for s in sentences:
            if not isinstance(s, str) or not s.strip():
                raise ValueError("cannot encode an empty or non-string sentence")
        if not sentences:
            return np.zeros((0, self.dimension), dtype=np.float32)
        if self._cache is None:
            out = self._encode(sentences)
        else:
            missing = [s for s in dict.fromkeys(sentences) if s not in self._cache]
            if missing:
                for s, v in zip(missing, self._encode(missing)):
                    self._cache[s] = v
            out = np.stack([self._cache[s] for s in sentences])
        if not np.isfinite(out).all():
            raise ValueError("encoder produced NaN or Inf")
        return out

    def _encode(self, sentences: list[str]) -> np.ndarray:
        import torch

        with torch.inference_mode():
            return np.asarray(self.model.encode(sentences, batch_size=self.batch_size,
                                                show_progress_bar=False), dtype=np.float32)


class HashingEncoder:
    """Deterministic random embeddings keyed by the sentence text (tests only)."""

    def __init__(self, dimension: int = 32):
        self.dimension = dimension
        self.path = "hashing-encoder"

    def info(self) -> dict:
        return {"path": self.path, "dimension": self.dimension}

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        rows = []
        for s in sentences:
            if not isinstance(s, str) or not s.strip():
                raise ValueError("cannot encode an empty or non-string sentence")
            seed = int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")
            rows.append(np.random.default_rng(seed).standard_normal(self.dimension))
        return np.asarray(rows, dtype=np.float32).reshape(len(rows), self.dimension)
