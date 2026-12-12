"""Attack registry.

`apply_attack(name, sentences, seed)` returns an `AttackOutput` holding the
transformed text and, when the attack preserves known boundaries, the
transformed sentence list (used for the oracle-boundary detection condition).
LLM paraphrase is run separately in batches (see `paraphrase.LLMParaphraser`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

import numpy as np

from ..common.text import join_sentences, normalize_text
from . import lexical, ocr_noise, sentence_ops


@dataclass
class AttackOutput:
    text: str
    sentences: list[str] | None   # None when boundaries are unknown after the attack


def _sentence_attack(fn: Callable) -> Callable:
    def run(sentences: list[str], rng: np.random.Generator) -> AttackOutput:
        out = fn(sentences, rng)
        return AttackOutput(join_sentences(out), out)
    return run


def _ocr(rate: float) -> Callable:
    def run(sentences: list[str], rng: np.random.Generator) -> AttackOutput:
        return AttackOutput(ocr_noise.ocr_noise(join_sentences(sentences), rng, rate), None)
    return run


def _normalize(sentences: list[str], rng: np.random.Generator) -> AttackOutput:
    return AttackOutput(normalize_text(join_sentences(sentences)), None)


ATTACKS: dict[str, Callable] = {
    "none": _sentence_attack(lambda s, r: list(s)),
    "normalize": _normalize,
    "reorder_30": _sentence_attack(partial(sentence_ops.reorder, fraction=0.3)),
    "reorder_100": _sentence_attack(partial(sentence_ops.reorder, fraction=1.0)),
    "delete_20": _sentence_attack(partial(sentence_ops.delete, fraction=0.2)),
    "delete_40": _sentence_attack(partial(sentence_ops.delete, fraction=0.4)),
    "duplicate_20": _sentence_attack(partial(sentence_ops.duplicate, fraction=0.2)),
    "split": _sentence_attack(partial(sentence_ops.split, fraction=0.6)),
    "merge": _sentence_attack(partial(sentence_ops.merge, fraction=0.6)),
    "punctuation": _sentence_attack(partial(sentence_ops.punctuation_change, rate=0.6)),
    "synonym_10": _sentence_attack(partial(lexical.synonym_replace, rate=0.10)),
    "synonym_30": _sentence_attack(partial(lexical.synonym_replace, rate=0.30)),
    "rule_paraphrase": _sentence_attack(partial(lexical.rule_paraphrase, strength=0.8)),
    "ocr_sim_2": _ocr(0.02),
    "ocr_sim_5": _ocr(0.05),
}


def apply_attack(name: str, sentences: list[str], seed: int = 0) -> AttackOutput:
    if name not in ATTACKS:
        raise KeyError(f"unknown attack {name!r}; choose from {sorted(ATTACKS)}")
    return ATTACKS[name](list(sentences), np.random.default_rng(seed))
