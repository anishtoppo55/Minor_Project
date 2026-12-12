"""Paths and configuration for the semantic watermarking study.

Settings follow the official SemStamp repository (commit 97db73d):
LSH with 3 bits, 8 k-means clusters, lmbd = 0.25 valid fraction,
hash_key = 15485863, LSH hyperplane seed = 1234.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass
from pathlib import Path

SEM_ROOT = Path(__file__).resolve().parents[3]          # repository root
REPO_ROOT = SEM_ROOT                                     # same folder (kept for older scripts)
KGW_DIR = SEM_ROOT / "kgw_baseline"                      # token-level KGW watermark (V0/V2)
MODELS_DIR = REPO_ROOT / "models"
NLTK_DIR = MODELS_DIR / "nltk_data"
OFFICIAL_DIR = SEM_ROOT / "official" / "SemStamp"

# Official constants (sampling_utils.py, sbert_lsh_model.py).
OFFICIAL_HASH_KEY = 15485863
OFFICIAL_LSH_SEED = 1234

ENCODER_PATH = os.environ.get("SEMWM_ENCODER", str(MODELS_DIR / "SemStamp-c4-sbert"))
GENERATOR_PATH = os.environ.get("WATERMARK_MODEL", str(MODELS_DIR / "Qwen2.5-0.5B-Instruct"))
EVAL_ENCODER_PATH = os.environ.get("SEMWM_EVAL_ENCODER", str(MODELS_DIR / "all-MiniLM-L6-v2"))
OFFICIAL_C4_CENTROIDS = OFFICIAL_DIR / "centroids" / "c4-cluster_8_centers.pt"


def key_to_int(secret_key: str | None, default: int) -> int:
    """Stable 63-bit integer from a secret key string (None keeps the official constant)."""
    if secret_key is None:
        return default
    return int.from_bytes(hashlib.sha256(secret_key.encode()).digest()[:8], "big") >> 1


@dataclass
class SemStampConfig:
    """SemStamp (LSH) parameters."""
    n_bits: int = 3                 # official --sp_dim for SemStamp
    lmbd: float = 0.25              # fraction of valid signatures
    margin: float = 0.02            # official README value (--delta 0.02); reject if any |cos(embedding, normal)| < margin
    secret_key: str | None = None   # None reproduces the official public constants
    max_trials: int = 100
    fallback: str = "accept"        # "accept" the last candidate (flagged) or "stop" the document

    def __post_init__(self) -> None:
        if not 1 <= self.n_bits <= 16:
            raise ValueError("n_bits must be in [1, 16]")
        if not 0 < self.lmbd < 1:
            raise ValueError("lmbd must be in (0, 1)")
        if int((2 ** self.n_bits) * self.lmbd) < 1:
            raise ValueError("lmbd * 2**n_bits must allow at least one valid signature")
        if self.margin < 0 or self.max_trials < 1:
            raise ValueError("margin must be >= 0 and max_trials >= 1")
        if self.fallback not in ("accept", "stop"):
            raise ValueError("fallback must be 'accept' or 'stop'")

    def public_dict(self) -> dict:
        d = asdict(self)
        d["secret_key"] = None if self.secret_key is None else "<set>"
        return d


@dataclass
class KSemStampConfig:
    """k-SemStamp (k-means) parameters."""
    k: int = 8                      # official --sp_dim for k-SemStamp
    lmbd: float = 0.25
    margin: float = 0.02            # official README value (--delta 0.02); (2nd - 1st) cosine distance gap
    secret_key: str | None = None
    max_trials: int = 100
    fallback: str = "accept"

    def __post_init__(self) -> None:
        if self.k < 2:
            raise ValueError("k must be >= 2")
        if not 0 < self.lmbd < 1:
            raise ValueError("lmbd must be in (0, 1)")
        if int(self.k * self.lmbd) < 1:
            raise ValueError("lmbd * k must allow at least one valid cluster")
        if self.margin < 0 or self.max_trials < 1:
            raise ValueError("margin must be >= 0 and max_trials >= 1")
        if self.fallback not in ("accept", "stop"):
            raise ValueError("fallback must be 'accept' or 'stop'")

    def public_dict(self) -> dict:
        d = asdict(self)
        d["secret_key"] = None if self.secret_key is None else "<set>"
        return d
