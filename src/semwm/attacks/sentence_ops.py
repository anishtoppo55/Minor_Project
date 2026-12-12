"""Sentence-level structural attacks. Each takes and returns a list of sentences,
so the transformed sentence boundaries are known exactly (oracle boundaries).
None of them sees the key or any detector score."""

from __future__ import annotations

import re

import numpy as np


def reorder(sentences: list[str], rng: np.random.Generator, fraction: float = 0.3) -> list[str]:
    """Shuffle a random subset of sentences among their own positions."""
    out = list(sentences)
    n = len(out)
    m = min(n, max(2, int(round(fraction * n))))
    if n < 2:
        return out
    idx = sorted(rng.choice(n, size=m, replace=False).tolist())
    for _ in range(10):  # re-draw so the order actually changes
        perm = rng.permutation(idx).tolist()
        if perm != idx:
            break
    for src, dst in zip(idx, perm):
        out[dst] = sentences[src]
    return out


def delete(sentences: list[str], rng: np.random.Generator, fraction: float = 0.2, keep_min: int = 2) -> list[str]:
    n = len(sentences)
    m = min(int(round(fraction * n)), max(0, n - keep_min))
    drop = set(rng.choice(n, size=m, replace=False).tolist()) if m else set()
    return [s for i, s in enumerate(sentences) if i not in drop]


def duplicate(sentences: list[str], rng: np.random.Generator, fraction: float = 0.2) -> list[str]:
    n = len(sentences)
    m = int(round(fraction * n))
    dup = set(rng.choice(n, size=m, replace=False).tolist()) if m else set()
    out: list[str] = []
    for i, s in enumerate(sentences):
        out.append(s)
        if i in dup:
            out.append(s)
    return out


_SPLIT_AT = re.compile(r",\s+(?:and|but|so|while|which)\s+|;\s+", re.IGNORECASE)


def split(sentences: list[str], rng: np.random.Generator, fraction: float = 0.5) -> list[str]:
    """Split sentences at a conjunction or semicolon into two sentences."""
    out: list[str] = []
    for s in sentences:
        match = _SPLIT_AT.search(s)
        if match and rng.random() < fraction and match.start() > 10 and len(s) - match.end() > 10:
            left = s[:match.start()].rstrip(",;") + "."
            right = s[match.end():]
            out.extend([left, right[0].upper() + right[1:]])
        else:
            out.append(s)
    return out


def merge(sentences: list[str], rng: np.random.Generator, fraction: float = 0.5) -> list[str]:
    """Join adjacent sentence pairs with ', and'."""
    out: list[str] = []
    i = 0
    while i < len(sentences):
        s = sentences[i]
        if i + 1 < len(sentences) and rng.random() < fraction and s[-1:] in ".!?":
            nxt = sentences[i + 1]
            out.append(s[:-1] + ", and " + nxt[0].lower() + nxt[1:])
            i += 2
        else:
            out.append(s)
            i += 1
    return out


def punctuation_change(sentences: list[str], rng: np.random.Generator, rate: float = 0.5) -> list[str]:
    """Swap some commas for semicolons or dashes. Sentence boundaries are unchanged."""
    out = []
    for s in sentences:
        def repl(m):
            return rng.choice([";", " -", ","]) if rng.random() < rate else m.group(0)
        out.append(re.sub(r",", repl, s))
    return out
