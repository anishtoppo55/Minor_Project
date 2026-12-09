"""LLM paraphrasing attack (levels P1 to P3), run on CPU with a small instruct model.

The paraphraser receives only the text and a level instruction. It never sees the
key, the detector, or any watermark score.
"""

from __future__ import annotations

from typing import Sequence

import torch

LEVELS = {
    "P1": "Lightly edit the text below. Change a few words and keep the sentence structure and order.",
    "P2": "Paraphrase the text below. Rephrase each sentence in different words but keep the order and meaning.",
    "P3": "Rewrite the text below completely. Use different vocabulary and sentence structure, "
          "and you may merge or split sentences, but keep all the facts and meaning.",
}


class LLMParaphraser:
    def __init__(self, model, tokenizer, temperature: float = 0.7, top_p: float = 0.95, max_new_tokens: int = 400,
                 batch_size: int = 4, seed: int = 0):
        self.model, self.tokenizer = model, tokenizer
        self.temperature, self.top_p, self.max_new_tokens = temperature, top_p, max_new_tokens
        self.batch_size = batch_size
        self.device = next(model.parameters()).device
        torch.manual_seed(seed)

    def info(self) -> dict:
        return {"model": getattr(self.model.config, "_name_or_path", "?"), "temperature": self.temperature,
                "top_p": self.top_p, "max_new_tokens": self.max_new_tokens}

    @torch.inference_mode()
    def paraphrase(self, texts: Sequence[str], level: str = "P2") -> list[str]:
        if level not in LEVELS:
            raise ValueError(f"level must be one of {sorted(LEVELS)}")
        outputs: list[str] = []
        for start in range(0, len(texts), self.batch_size):
            prompts = []
            for text in texts[start:start + self.batch_size]:
                msg = [{"role": "user", "content": f"{LEVELS[level]} Output only the rewritten text.\n\n{text}"}]
                prompts.append(self.tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
            enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            gen = self.model.generate(**enc, do_sample=True, temperature=self.temperature, top_p=self.top_p,
                                      max_new_tokens=self.max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
            outputs += [" ".join(t.split()) for t in
                        self.tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
        return outputs
