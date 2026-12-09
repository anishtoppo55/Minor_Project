"""SIMULATED OCR noise.

This is a character-confusion model, not real OCR. Use it to probe sensitivity
to recognition errors when no OCR engine is available, and label results as
"simulated". Real OCR belongs in `documents.pdf_ocr`.
"""

from __future__ import annotations

import re

import numpy as np

_CONFUSIONS = [("rn", "m"), ("m", "rn"), ("cl", "d"), ("vv", "w"), ("li", "h"), ("l", "1"), ("O", "0"),
               ("I", "l"), ("e", "c"), ("a", "o"), ("u", "v"), ("h", "b"), ("0", "O"), ("1", "l")]


def ocr_noise(text: str, rng: np.random.Generator, char_error_rate: float = 0.02) -> str:
    """Apply character confusions at about `char_error_rate`, plus occasional dropped
    characters, split hyphenated words and merged spaces. Returns plain text."""
    out = []
    for word in text.split(" "):
        w = word
        for src, dst in _CONFUSIONS:
            if src in w and rng.random() < char_error_rate * 3:
                i = w.find(src)
                w = w[:i] + dst + w[i + len(src):]
        if len(w) > 4 and rng.random() < char_error_rate:
            i = int(rng.integers(1, len(w) - 1))
            w = w[:i] + w[i + 1:]
        if len(w) > 8 and rng.random() < char_error_rate * 2:
            i = int(rng.integers(3, len(w) - 3))
            w = w[:i] + "- " + w[i:]
        out.append(w)
    text = " ".join(out)
    return re.sub(r"\s+([.,;:!?])", r"\1", text) if rng.random() < 0.5 else text


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein distance divided by reference length."""
    a, b = reference, hypothesis
    if not a:
        return float(len(b) > 0)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


def word_error_rate(reference: str, hypothesis: str) -> float:
    a, b = reference.split(), hypothesis.split()
    if not a:
        return float(len(b) > 0)
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        cur = [i]
        for j, wb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wa != wb)))
        prev = cur
    return prev[-1] / len(a)
