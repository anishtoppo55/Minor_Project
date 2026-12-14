"""Token-level green-list bias as a Hugging Face logits processor.

Mirrors `kgw_baseline/generate.py`: the context is the last `context_width` ids of the whole
sequence (prompt included), the seed comes from `context_seed`, and `delta` is added to green
logits before temperature and top-p (transformers applies custom processors before those
warpers). Text generated with it is therefore detected by `kgw_baseline.detect`.
"""

from __future__ import annotations

import torch
from transformers import LogitsProcessor

from .adapter import _ensure_parent_on_path


class GreenListProcessor(LogitsProcessor):
    """Adds `wm_cfg.delta` to the logits of green tokens, per batch row.

    `wm_cfg` is a kgw_baseline WatermarkConfig (None or delta == 0 makes this a no-op).
    `temperature` is only used by the optional entropy gating of the config.
    """

    def __init__(self, wm_cfg, temperature: float = 1.0, max_cache: int = 4096):
        _ensure_parent_on_path()
        self.cfg, self.temperature, self.max_cache = wm_cfg, temperature, max_cache
        self._masks: dict[tuple[int, int, str], torch.Tensor] = {}

    @property
    def active(self) -> bool:
        return self.cfg is not None and self.cfg.delta != 0.0

    def _mask(self, seed: int, vocab_size: int, device) -> torch.Tensor:
        from watermark import get_green_mask

        k = (seed, vocab_size, str(device))
        if k not in self._masks:
            if len(self._masks) >= self.max_cache:
                self._masks.clear()
            self._masks[k] = get_green_mask(vocab_size, seed, self.cfg.green_fraction, device)
        return self._masks[k]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if not self.active:
            return scores
        from generate import entropy_deltas
        from watermark import apply_watermark, context_seed

        cfg, vocab = self.cfg, scores.shape[-1]
        masks = torch.zeros_like(scores, dtype=torch.bool)
        for b in range(input_ids.shape[0]):
            ctx = input_ids[b, -cfg.context_width:].tolist()
            masks[b] = self._mask(context_seed(ctx, cfg.secret_key, cfg.hash_mode), vocab, scores.device)
        deltas = entropy_deltas(scores.float(), self.temperature, cfg)
        return apply_watermark(scores, masks, deltas.to(scores.dtype))
