"""Grounded sentence candidates for rewriting a document.

The document is rewritten paragraph by paragraph. For each target sentence the
LM sees the source paragraph and the rewrite written so far for that paragraph,
and proposes several possible next sentences. SemStamp rejection sampling
(`semwm.core.generate_document`) then keeps one whose LSH signature is valid.

Candidates are filtered before SemStamp sees them. A filtered candidate counts
as an empty attempt. A candidate is dropped when it:
  * is not a single scorable sentence,
  * would merge with the previous sentence when the paragraph is re-split,
  * repeats a sentence already written,
  * contains a number that is not in the source paragraph (a cheap guard against invented facts),
  * is too far in meaning from the source paragraph (`min_similarity`, separate evaluation encoder).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from ..common.text import split_sentences
from .chain import is_scorable, scorable_sentences

_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text)}


@dataclass
class RewritePlan:
    """Maps chain position -> (prose block, position inside the block)."""
    sources: list[str]                       # source text of each prose block
    targets: list[int]                       # sentences to write for each prose block
    block_of: list[int] = field(default_factory=list)
    offset: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.block_of, self.offset = [], []
        start = 0
        for j, n in enumerate(self.targets):
            self.offset.append(start)
            self.block_of += [j] * n
            start += n

    @property
    def total(self) -> int:
        return sum(self.targets)

    def locate(self, k: int) -> tuple[int, int]:
        j = self.block_of[k]
        return j, k - self.offset[j]


def make_plan(prose_texts: Sequence[str], max_sentences_per_block: int = 12) -> RewritePlan:
    targets = [max(1, min(len(scorable_sentences(t)), max_sentences_per_block)) for t in prose_texts]
    return RewritePlan(list(prose_texts), targets)


def accept_text(cand: str, written: Sequence[str], source: str) -> bool:
    """Filters that need no model (see module docstring)."""
    if not cand or not is_scorable(cand) or split_sentences(cand) != [cand]:
        return False
    if cand in written:
        return False
    if written and split_sentences(" ".join([*written, cand])) != [*written, cand]:
        return False
    return numbers(cand) <= numbers(source)


INSTRUCTION = ("Rewrite the paragraph below in your own words as exactly {n} sentence{s}. "
               "Keep every fact, number and name. Do not add information that is not in the paragraph.\n\n"
               "Paragraph:\n{source}")


class GroundedGenerator:
    def __init__(self, model, tokenizer, plan: RewritePlan, eval_encoder=None, min_similarity: float = 0.5,
                 max_new_tokens: int = 72, temperature: float = 0.9, top_p: float = 0.95,
                 repetition_penalty: float = 1.05, seed: int | None = None):
        self.model, self.tokenizer, self.plan = model, tokenizer, plan
        self.eval_encoder, self.min_similarity = eval_encoder, min_similarity
        self.max_new_tokens, self.temperature, self.top_p = max_new_tokens, temperature, top_p
        self.repetition_penalty = repetition_penalty
        self.device = next(model.parameters()).device
        self.filtered = 0
        self._source_vec: dict[int, np.ndarray] = {}
        if seed is not None:
            torch.manual_seed(seed)

    def _prompt(self, j: int, written: Sequence[str]) -> str:
        n = self.plan.targets[j]
        msg = [{"role": "user", "content": INSTRUCTION.format(n=n, s="" if n == 1 else "s",
                                                                source=self.plan.sources[j])}]
        text = self.tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        return text + " ".join(written) + (" " if written else "")

    def _similar_enough(self, j: int, cands: list[str]) -> list[bool]:
        if self.eval_encoder is None or self.min_similarity <= 0 or not cands:
            return [True] * len(cands)
        if j not in self._source_vec:
            self._source_vec[j] = self.eval_encoder.encode([self.plan.sources[j]])[0]
        src = self._source_vec[j]
        vecs = self.eval_encoder.encode(cands)
        sims = vecs @ src / np.maximum(np.linalg.norm(vecs, axis=1) * np.linalg.norm(src), 1e-12)
        return [bool(s >= self.min_similarity) for s in sims]

    @torch.inference_mode()
    def candidates(self, context: Sequence[str], n: int) -> list[str]:
        from ..generation import SentenceEnd, first_sentence
        from transformers import StoppingCriteriaList

        k = len(context)
        j, _ = self.plan.locate(k)
        written = list(context[self.plan.offset[j]:k])
        enc = self.tokenizer(self._prompt(j, written), return_tensors="pt", add_special_tokens=False).to(self.device)
        out = self.model.generate(
            **enc, do_sample=True, temperature=self.temperature, top_p=self.top_p, max_new_tokens=self.max_new_tokens,
            min_new_tokens=6, num_return_sequences=n, repetition_penalty=self.repetition_penalty,
            pad_token_id=self.tokenizer.pad_token_id,
            stopping_criteria=StoppingCriteriaList([SentenceEnd(self.tokenizer, enc["input_ids"].shape[1])]))
        texts = self.tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        cands = [first_sentence(t, min_words=4) for t in texts]
        cands = [c if accept_text(c, written, self.plan.sources[j]) else "" for c in cands]
        keep = self._similar_enough(j, [c for c in cands if c])
        it = iter(keep)
        cands = [c if c and next(it) else "" for c in cands]
        self.filtered += sum(1 for c in cands if not c)
        return cands
