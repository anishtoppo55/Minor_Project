"""Adapter to the token-level KGW watermark (V0 / V2) in the parent project.

Keeps the KGW baseline separate from the semantic code: it only imports the
parent's `generate`, `detect`, `calibrated` and `config` modules.
"""

from __future__ import annotations

import sys

from ..common.config import REPO_ROOT


def _ensure_parent_on_path() -> None:
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.append(root)


def make_kgw_config(secret_key: str = "kgw-study-key", delta: float = 2.0, gamma: float = 0.5,
                    context_width: int = 4, hash_mode: str = "ordered", **kwargs):
    _ensure_parent_on_path()
    from config import WatermarkConfig

    return WatermarkConfig(secret_key=secret_key, delta=delta, green_fraction=gamma,
                           context_width=context_width, hash_mode=hash_mode, **kwargs)


def kgw_generate(model, tokenizer, prompts, wm_cfg, max_new_tokens: int = 200, temperature: float = 0.8,
                 top_p: float = 0.95, seed: int = 0) -> list[dict]:
    """Token-level generation. `wm_cfg=None` produces normal text."""
    _ensure_parent_on_path()
    from config import GenerationConfig
    from generate import generate_texts

    gen_cfg = GenerationConfig(max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
    return generate_texts(model, tokenizer, list(prompts), wm_cfg, gen_cfg, seed=seed)


def kgw_detect(text: str, tokenizer, vocab_size: int, wm_cfg, alpha: float = 0.01) -> dict:
    """Calibrated exact test plus the plain z-score on re-tokenised text."""
    _ensure_parent_on_path()
    from calibrated import detect_calibrated
    from detect import detect_token_ids

    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    z = detect_token_ids(ids, vocab_size, wm_cfg)
    cal = detect_calibrated(ids, vocab_size, wm_cfg, alpha)
    return {"method": "kgw", "tokens_evaluated": z["tokens_evaluated"], "green_ratio": z["green_ratio"],
            "z_score": z["z_score"], "p_value": cal["p_value"], "alpha": alpha,
            "detected": bool(cal["watermark_detected"]), "status": "ok" if z["tokens_evaluated"] >= 25 else "insufficient_evidence"}
