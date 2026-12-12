"""Lexical attacks: WordNet synonym replacement and a small rule-based paraphraser."""

from __future__ import annotations

import re

import numpy as np

from ..common import text as _text  # noqa: F401  (importing it sets NLTK_DATA)

_STOP = set("""a an the and or but if then than that this those these there here is are was were be been being am
do does did have has had not no nor so as at by for from in into of on onto over to up with without it its he she
they them his her their we you your our i me my who whom whose which what when where why how can could may might
must shall should will would also very more most much many some any each both few other such only own same too""".split())


def synonym_replace(sentences: list[str], rng: np.random.Generator, rate: float = 0.2) -> list[str]:
    """Replace a fraction of content words with a WordNet synonym (no POS tagging, so noisy)."""
    from nltk.corpus import wordnet as wn

    def pick(word: str) -> str | None:
        lemmas = []
        for syn in wn.synsets(word.lower()):
            for lem in syn.lemmas():
                name = lem.name()
                if "_" not in name and name.lower() != word.lower() and name.isalpha():
                    lemmas.append(name)
        return lemmas[int(rng.integers(len(lemmas)))] if lemmas else None

    out = []
    for s in sentences:
        def repl(m):
            w = m.group(0)
            if len(w) <= 3 or w.lower() in _STOP or rng.random() >= rate:
                return w
            syn = pick(w)
            if syn is None:
                return w
            return syn.capitalize() if w[0].isupper() else syn.lower()
        out.append(re.sub(r"[A-Za-z]+", repl, s))
    return out


_PHRASES = [
    (r"\bHowever,", "But"), (r"\bTherefore,", "So"), (r"\bIn addition,", "Also,"), (r"\bFor example,", "For instance,"),
    (r"\bimportant\b", "key"), (r"\bhelps\b", "lets us"), (r"\buse\b", "make use of"), (r"\bshow\b", "demonstrate"),
    (r"\bbig\b", "large"), (r"\bmany\b", "numerous"), (r"\bmainly\b", "chiefly"), (r"\bbecause\b", "since"),
    (r"\bis called\b", "is known as"), (r"\bcan be\b", "may be"), (r"\bin order to\b", "to"),
]
_CONTRACT = [(r"\bdo not\b", "don't"), (r"\bdoes not\b", "doesn't"), (r"\bit is\b", "it's"), (r"\bcannot\b", "can't"),
             (r"\bthat is\b", "that's"), (r"\bthey are\b", "they're")]


def rule_paraphrase(sentences: list[str], rng: np.random.Generator, strength: float = 0.7) -> list[str]:
    """Offline phrase-table rewrite. A weak stand-in for an LLM paraphraser."""
    out = []
    for s in sentences:
        for pat, rep in _PHRASES + _CONTRACT:
            if rng.random() < strength:
                s = re.sub(pat, rep, s)
        out.append(s)
    return out
