"""Token mark (KGW green list) detection for documents, plus the combined verdict.

The token detector needs only the Qwen tokenizer files and `config.json` from the
generator folder (no model weights, no torch), loaded lazily so importing this module
is cheap and tests without models still work.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..common.config import GENERATOR_PATH


def combined_p(p_token: float | None, p_sentence: float | None) -> float | None:
    """Bonferroni combination of the two marks: min(1, 2 * min(p_token, p_sentence)).

    A mark that does not apply (None) is ignored; with one mark left the p-value is that
    mark's own p-value (a single test needs no correction). None when neither applies.
    """
    ps = [p for p in (p_token, p_sentence) if p is not None]
    if not ps:
        return None
    if len(ps) == 1:
        return float(ps[0])
    return min(1.0, 2.0 * min(ps))


class LightTokenizer:
    """Callable with the small slice of the Hugging Face tokenizer API the detectors use."""

    def __init__(self, tokenizer_file: str | Path):
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_file))

    def __call__(self, text: str, add_special_tokens: bool = False, **_kwargs) -> dict:
        r = self._tok.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": r.ids, "offset_mapping": r.offsets}


@lru_cache(maxsize=2)
def load_light_tokenizer(model_path: str = GENERATOR_PATH) -> tuple[LightTokenizer, int]:
    """(tokenizer, vocab_size) from the local generator folder."""
    path = Path(model_path)
    vocab = json.loads((path / "config.json").read_text(encoding="utf-8"))["vocab_size"]
    return LightTokenizer(path / "tokenizer.json"), int(vocab)


def token_detect(text: str, token_key: str, delta: float = 2.0, gamma: float = 0.5, context_width: int = 4,
                 alpha: float = 0.01, model_path: str = GENERATOR_PATH) -> dict:
    """Calibrated token-mark test on the whole text (adapter.kgw_detect with the token sub-key)."""
    from ..kgw.adapter import kgw_detect, make_kgw_config

    tokenizer, vocab = load_light_tokenizer(model_path)
    cfg = make_kgw_config(secret_key=token_key, delta=delta, gamma=gamma, context_width=context_width)
    return kgw_detect(text, tokenizer, vocab, cfg, alpha)


def region_summary(scan: dict) -> dict | None:
    """Best region of a PdfWatermarkScanner result: page, text span and p-values."""
    best = scan.get("highlight_region") or scan.get("best_region")
    if not best:
        return None
    page = scan["pages"][best["page"] - 1]
    return {"page": best["page"], "start": best["start"], "end": best["end"],
            "text": page["text"][best["start"]:best["end"]], "p_value": best["p_value"],
            "adjusted_p": best["adjusted_p"], "significant": bool(scan.get("verdict") == "detected"),
            "pages_scored": scan.get("pages_scored"), "candidate_count": scan.get("candidate_count")}


def scan_pdf_regions(path: str | Path, token_key: str, delta: float = 2.0, gamma: float = 0.5,
                     context_width: int = 4, alpha: float = 0.01, ocr: bool = False,
                     model_path: str = GENERATOR_PATH) -> dict:
    """Page/window search (kgw_baseline PdfWatermarkScanner). Returns the scan plus 'best_region'."""
    from ..kgw.adapter import _ensure_parent_on_path, make_kgw_config

    _ensure_parent_on_path()
    from localize_pdf import PdfWatermarkScanner

    from detect import WatermarkDetector

    tokenizer, vocab = load_light_tokenizer(model_path)
    cfg = make_kgw_config(secret_key=token_key, delta=delta, gamma=gamma, context_width=context_width)
    scanner = PdfWatermarkScanner(WatermarkDetector(tokenizer, vocab, cfg))
    scan = scanner.scan_pdf(Path(path), ocr=ocr)
    scan["best_region_summary"] = region_summary(scan)
    return scan


def add_token_checks(checks: dict, text: str, token_key: str | None, delta: float, gamma: float,
                     context_width: int, alpha: float) -> None:
    """Add "token" (own key) and "token_wrong_key" (control) checks to a generation report's checks."""
    if token_key is None:
        return
    try:
        checks["token"] = token_detect(text, token_key, delta, gamma, context_width, alpha)
        checks["token_wrong_key"] = token_detect(text, token_key + "|wrong", delta, gamma, context_width, alpha)
    except (OSError, KeyError, ImportError) as exc:  # tokenizer files missing
        checks["token"] = {"status": f"unavailable: {exc}"}
