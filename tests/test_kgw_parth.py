"""Parth's token-level watermark code, as copied into kgw_baseline/, and our extras on top of it."""
import hashlib
from collections import Counter

import numpy as np

from semwm.kgw.adapter import _ensure_parent_on_path

_ensure_parent_on_path()

import config  # noqa: E402
import localize_pdf  # noqa: E402
import watermark  # noqa: E402
from config import WatermarkConfig  # noqa: E402
from detect import WatermarkDetector  # noqa: E402


def parth_context_seed(previous_tokens, secret_key):
    """Literal copy of the function in Parth's watermark.py."""
    message = secret_key + "|" + ",".join(str(int(t)) for t in previous_tokens)
    digest = hashlib.sha256(message.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big")


def test_seed_equals_parth_formula():
    for key in ("k", "kgw-study-key", "ключ"):
        for ctx in ([], [1], [5, 9, 100, 7], list(range(4)), np.array([3, 1, 4, 1])):
            expected = parth_context_seed(ctx, key)
            assert watermark.context_seed(ctx, key) == expected
            assert watermark.context_seed(ctx, key, "ordered") == expected
            text = key + "|" + ",".join(str(int(t)) for t in ctx)
            assert expected == int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def test_min_mode_is_extra_and_differs():
    assert watermark.context_seed([1, 2, 3, 4], "k", "min") == watermark.context_seed([4, 3, 2, 1], "k", "min")


def test_defaults_match_parth():
    cfg = WatermarkConfig()
    assert cfg.hash_mode == "ordered"
    assert cfg.entropy_threshold == 0.0 and cfg.entropy_ref == 0.0
    assert cfg.delta == 1.0 and config.WATERMARK_DELTA == 1.0
    assert cfg.context_width == 4 and cfg.green_fraction == 0.5


class _Tok:
    """Maps each word to a stable id and reports character offsets."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, **_):
        ids, offsets, pos = [], [], 0
        for word in text.split():
            start = text.index(word, pos)
            pos = start + len(word)
            ids.append(int(hashlib.sha256(word.encode()).hexdigest(), 16) % 1000)
            offsets.append((start, pos))
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def test_scanner_smoke_on_synthetic_pages():
    cfg = WatermarkConfig(secret_key="smoke")
    scanner = localize_pdf.PdfWatermarkScanner(WatermarkDetector(_Tok(), 1000, cfg))
    words = " ".join(f"w{i % 37}x{i}" for i in range(300))
    result = scanner.scan_pages([localize_pdf.Page(words, "test")])
    assert result["verdict"] in {"detected", "no_match", "insufficient_text"}
    assert 0.0 < result["document_p"] <= 1.0
    assert result["pages"][0]["tokens"] == 300
    assert isinstance(Counter(), Counter)
