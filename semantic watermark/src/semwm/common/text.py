"""Sentence segmentation shared by every generator, attack and detector."""

from __future__ import annotations

import os
import re
import unicodedata

from .config import NLTK_DIR

os.environ.setdefault("NLTK_DATA", str(NLTK_DIR))

_FALLBACK_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])")
_punkt_ok: bool | None = None
_punkt = None
# Abbreviations that NLTK's English punkt model splits after ("e.g." | "for tests").
# "etc." and "no." are left out because they often end a sentence.
ABBREVIATIONS = {"e.g", "i.e", "fig", "figs", "al", "vs", "cf", "approx", "eq", "eqs", "sec", "dr", "mr", "ms", "prof"}


def _tokenizer():
    global _punkt
    if _punkt is None:
        try:
            from nltk.tokenize import PunktTokenizer

            _punkt = PunktTokenizer("english")
            _punkt._params.abbrev_types.update(ABBREVIATIONS)
        except (ImportError, LookupError, OSError):
            from nltk.tokenize import sent_tokenize

            _punkt = type("_Plain", (), {"tokenize": staticmethod(sent_tokenize)})()
    return _punkt


def punkt_available() -> bool:
    global _punkt_ok
    if _punkt_ok is None:
        try:
            from nltk.tokenize import sent_tokenize

            sent_tokenize("One. Two.")
            _punkt_ok = True
        except (LookupError, OSError, PermissionError):
            _punkt_ok = False
    return _punkt_ok


def split_sentences(text: str, method: str = "nltk") -> list[str]:
    """Split text into sentences (nltk punkt like the official code, regex fallback)."""
    text = text.strip()
    if not text:
        return []
    if method == "nltk" and punkt_available():
        return [s.strip() for s in _tokenizer().tokenize(text) if s.strip()]
    return [s.strip() for s in _FALLBACK_SPLIT.split(text) if s.strip()]


def join_sentences(sentences: list[str]) -> str:
    return " ".join(s.strip() for s in sentences if s.strip())


def normalize_text(text: str) -> str:
    """NFKC, straight quotes, single spaces. Used when comparing recovered text."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip()
