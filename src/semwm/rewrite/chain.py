"""Which sentences carry the watermark.

The writer and the detector must agree on the exact list of sentences, so both
use `chain_sentences`. A sentence is *scorable* when it has at least
`MIN_WORDS` words and ends with sentence punctuation. Headings, captions, list
fragments and other short lines are left out of the chain.
"""

from __future__ import annotations

import re
from typing import Iterable

from ..common.text import split_sentences

MIN_WORDS = 4
_END = re.compile(r"[.!?][\"'\u201d\u2019)\]]*$")


def is_scorable(sentence: str) -> bool:
    s = sentence.strip()
    return len(s.split()) >= MIN_WORDS and bool(_END.search(s))


def scorable_sentences(text: str) -> list[str]:
    return [s for s in split_sentences(text) if is_scorable(s)]


def chain_sentences(blocks: Iterable) -> list[str]:
    """Scorable sentences of all prose blocks, in reading order."""
    out: list[str] = []
    for b in blocks:
        if b.kind == "prose":
            out += scorable_sentences(b.text)
    return out


def chain_from_text(text: str) -> list[str]:
    """Chain for plain recovered text (PDF extraction, OCR, pasted text)."""
    return scorable_sentences(text)
