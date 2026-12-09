import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("NLTK_DATA", str(ROOT.parent / "models" / "nltk_data"))

import numpy as np
import pytest

from semwm.encoders.sentence_encoder import HashingEncoder


class RandomSentenceGenerator:
    """Unconstrained candidate sentences made of random words (no LM needed)."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def candidates(self, context, n):
        self.calls += 1
        return [" ".join(f"w{int(self.rng.integers(10_000))}" for _ in range(6)) + "." for _ in range(n)]


@pytest.fixture
def encoder():
    return HashingEncoder(32)


@pytest.fixture
def generator():
    return RandomSentenceGenerator(0)
