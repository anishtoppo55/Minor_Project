"""Text-quality and similarity metrics.

Similarity uses an evaluation encoder that is *not* the watermark encoder, so
that "meaning preserved" is not judged by the same model that defines the mark.
Embedding similarity does not prove that facts are preserved; check a sample by hand.
"""

from __future__ import annotations

import math

import numpy as np
import torch


@torch.inference_mode()
def conditional_perplexity(model, tokenizer, prompt: str, text: str) -> float:
    """Perplexity of `text` as the assistant reply to `prompt` (scored by the generation LM)."""
    if not text.strip():
        return float("nan")
    device = next(model.parameters()).device
    if getattr(tokenizer, "chat_template", None):
        ctx = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True)
    else:
        ctx = prompt + "\n"
    ctx_ids = tokenizer(ctx, add_special_tokens=False)["input_ids"]
    txt_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([ctx_ids + txt_ids], device=device)
    logits = model(input_ids=ids).logits[0, :-1].float()
    nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="none")[len(ctx_ids) - 1:]
    return math.exp(nll.mean().item())


def repetition_rate(text: str, n: int = 3) -> float:
    """Fraction of repeated word n-grams."""
    words = text.lower().split()
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams) if grams else 0.0


def text_similarity(eval_encoder, original: str, transformed: str) -> float:
    """Cosine similarity of whole-document embeddings under the evaluation encoder."""
    if not original.strip() or not transformed.strip():
        return float("nan")
    a, b = eval_encoder.encode([original, transformed])
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
