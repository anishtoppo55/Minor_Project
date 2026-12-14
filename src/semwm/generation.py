"""Sentence-candidate generators backed by a causal LM (CPU friendly).

`LMSentenceGenerator` continues a response sentence by sentence: the sentences
accepted so far are placed as the start of the assistant turn and the model is
sampled for a few tokens; the first complete sentence is the candidate. Several
candidates are drawn in one batch (`num_return_sequences`) to amortise CPU cost.
"""

from __future__ import annotations

from typing import Sequence

import re

import torch
from transformers import LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

from .common.text import split_sentences

_END = re.compile(r"[.!?][\"')\]]*\s+\S")


class SentenceEnd(StoppingCriteria):
    """Per-row stop once the text holds one complete sentence plus the start of the next.

    Like the official SemStamp criterion, the sentence splitter decides (two sentences = done), so a
    "." inside "Qwen2.5", "+2.0" or "e.g." does not end generation. A cheap regex (punctuation,
    whitespace, next character) gates the splitter call. Rows that end naturally stop at EOS.
    """

    def __init__(self, tokenizer, prompt_len: int, min_words: int = 3):
        self.tokenizer, self.prompt_len, self.min_words = tokenizer, prompt_len, min_words

    def __call__(self, input_ids, scores, **kwargs):
        texts = self.tokenizer.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)
        done = [bool(_END.search(t.strip())) and len(split_sentences(" ".join(t.split()))) >= 2 for t in texts]
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def pick_device(device: str | None = None) -> str:
    """"auto"/None -> "cuda" when a GPU is visible, else "cpu"."""
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_lm(path: str, device: str | None = None, threads: int | None = 4):
    """Load the generation LM. float16 on GPU, float32 on CPU (with `threads` CPU threads)."""
    device = pick_device(device)
    if device == "cpu" and threads:
        torch.set_num_threads(threads)  # 4 threads measured faster than 8 on the dev CPU
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device)
    model.eval()
    return model, tok


class LMSentenceGenerator:
    def __init__(self, model, tokenizer, prompt: str, max_new_tokens: int = 64, temperature: float = 0.8,
                 top_p: float = 0.95, seed: int | None = None, system: str | None = None,
                 min_new_tokens: int = 8, repetition_penalty: float = 1.0, token_cfg=None):
        self.model, self.tokenizer, self.prompt = model, tokenizer, prompt
        self.max_new_tokens, self.temperature, self.top_p = max_new_tokens, temperature, top_p
        self.device = next(model.parameters()).device
        self.system = system
        self.min_new_tokens = min_new_tokens
        self.repetition_penalty = repetition_penalty
        # Optional kgw_baseline WatermarkConfig: candidates then carry the token green-list mark.
        self.token_cfg = token_cfg
        if seed is not None:
            torch.manual_seed(seed)

    def _context_text(self, context: Sequence[str]) -> str:
        messages = ([{"role": "system", "content": self.system}] if self.system else [])
        messages.append({"role": "user", "content": self.prompt})
        if getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = self.prompt + "\n"
        # With the token mark the text is left without a trailing space: the first new token then
        # carries its own leading space, so its 4-token context matches whole-document detection.
        return text + " ".join(context) + (" " if context and self.token_cfg is None else "")

    def _processors(self):
        from .kgw.processor import GreenListProcessor

        if self.token_cfg is None:
            return None
        if getattr(self, "_processor", None) is None:   # one processor keeps its green-mask cache across calls
            self._processor = GreenListProcessor(self.token_cfg, self.temperature)
        return LogitsProcessorList([self._processor])

    @torch.inference_mode()
    def candidates(self, context: Sequence[str], n: int) -> list[str]:
        enc = self.tokenizer(self._context_text(context), return_tensors="pt", add_special_tokens=False).to(self.device)
        out = self.model.generate(**enc, do_sample=True, temperature=self.temperature, top_p=self.top_p,
                                  max_new_tokens=self.max_new_tokens, min_new_tokens=self.min_new_tokens,
                                  num_return_sequences=n, repetition_penalty=self.repetition_penalty,
                                  logits_processor=self._processors(),
                                  pad_token_id=self.tokenizer.pad_token_id,
                                  stopping_criteria=StoppingCriteriaList(
                                      [SentenceEnd(self.tokenizer, enc["input_ids"].shape[1])]))
        texts = self.tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [first_sentence(t) for t in texts]


def first_sentence(text: str, min_words: int = 3) -> str:
    """First complete sentence of `text`; "" if the text has no sentence end or is too short."""
    text = " ".join(text.split())
    sents = split_sentences(text)
    if not sents:
        return ""
    first = sents[0]
    complete = len(sents) > 1 or first[-1] in ".!?"
    if not complete or len(first.split()) < min_words:
        return ""
    return first
