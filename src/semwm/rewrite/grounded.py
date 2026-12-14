"""Fact-steered sentence candidates for rewriting a document.

Each prose paragraph is split into its source sentences ("facts"). Every rewritten
sentence restates exactly one fact, so the rewrite keeps all of them. The order is
free: each batch of candidates targets one fact that is still uncovered, cycling
through them, and SemStamp keeps the first candidate whose LSH signature is valid.

Different facts mean different things, so they fall in different LSH regions. That
gives the sampler real choices. Paraphrases of a single fixed sentence nearly all
share one region (scripts/probe_paraphrase_regions.py; first Kaggle pilot).

The prompt shows the source paragraph and the one fact, and does not depend on what
has been written so far. Candidates drawn offline for each fact (semwm.rewrite.pools)
are therefore the same candidates an online run would draw, which makes the
parameter sweep a faithful replay.

Candidate filters (reasons are counted, see REASONS):
  empty        nothing usable was generated
  incomplete   no sentence end within the token limit
  not_single   more than one sentence
  short        fewer than 4 words or no end punctuation (not scorable)
  copy         the source sentence itself (after normalising case, spaces and punctuation); a copy keeps
               the original's LSH region, so the unwatermarked source would share those transitions
  new_number   contains a number that is not in the source paragraph
  dissimilar   similarity to the fact below `min_similarity` (evaluation encoder)
  repeat       identical to a sentence already written
  merges       would merge with the previous sentence when the paragraph is re-split
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from ..common.text import split_sentences
from .chain import is_scorable, scorable_sentences

_NUM = re.compile(r"\d+(?:[.,]\d+)*")
REASONS = ("empty", "incomplete", "not_single", "short", "copy", "new_number", "dissimilar", "repeat", "merges")
_NORM = re.compile(r"[^a-z0-9]+")


def normalized(text: str) -> str:
    return _NORM.sub(" ", text.lower()).strip()


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text)}


@dataclass
class RewritePlan:
    """Prose blocks, their facts, and chain position -> (block, position inside the block)."""
    sources: list[str]                       # source text of each prose block
    facts: list[list[str]]                   # scorable source sentences of each block
    block_of: list[int] = field(default_factory=list)
    offset: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.block_of, self.offset = [], []
        start = 0
        for j, fs in enumerate(self.facts):
            self.offset.append(start)
            self.block_of += [j] * len(fs)
            start += len(fs)

    @property
    def targets(self) -> list[int]:
        return [len(fs) for fs in self.facts]

    @property
    def total(self) -> int:
        return sum(self.targets)

    def locate(self, k: int) -> tuple[int, int]:
        j = self.block_of[k]
        return j, k - self.offset[j]


def make_plan(prose_texts: Sequence[str], max_sentences_per_block: int = 12) -> RewritePlan:
    facts = []
    for t in prose_texts:
        fs = scorable_sentences(t)[:max_sentences_per_block]
        facts.append(fs if fs else [t.strip()])
    return RewritePlan(list(prose_texts), facts)


def candidate_reasons(cand: str, paragraph: str, fact: str | None = None) -> list[str]:
    """Context-free filter reasons for an extracted candidate ("" means nothing usable)."""
    if not cand:
        return ["empty"]
    reasons = []
    if fact is not None and normalized(cand) == normalized(fact):
        reasons.append("copy")
    if split_sentences(cand) != [cand]:
        reasons.append("not_single")
    if not is_scorable(cand):
        reasons.append("short")
    if not numbers(cand) <= numbers(paragraph):
        reasons.append("new_number")
    return reasons


def context_reasons(cand: str, written: Sequence[str]) -> list[str]:
    """Filter reasons that depend on the sentences already written in this paragraph."""
    if cand in written:
        return ["repeat"]
    if written and split_sentences(" ".join([*written, cand])) != [*written, cand]:
        return ["merges"]
    return []


FACT_INSTRUCTION = ("Here is a paragraph:\n\n{paragraph}\n\n"
                    "Rewrite this sentence from the paragraph in your own words, as one complete sentence. "
                    "Keep its facts, numbers and names, and do not add information.\n\nSentence: {fact}")


class FactRewriter:
    """Samples rewrites of one fact. Shared by offline pool collection and online generation."""

    def __init__(self, model, tokenizer, top_p: float = 0.95, repetition_penalty: float = 1.05, batch: int = 64, token_cfg=None):
        self.model, self.tokenizer = model, tokenizer
        self.token_cfg = token_cfg  # kgw_baseline WatermarkConfig or None
        self.top_p, self.repetition_penalty, self.batch = top_p, repetition_penalty, batch
        self.device = next(model.parameters()).device

    def prompt(self, paragraph: str, fact: str) -> str:
        msg = [{"role": "user", "content": FACT_INSTRUCTION.format(paragraph=paragraph, fact=fact)}]
        return self.tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

    def max_new_tokens(self, fact: str) -> int:
        return max(64, int(1.8 * len(self.tokenizer(fact, add_special_tokens=False)["input_ids"])) + 16)

    @torch.inference_mode()
    def sample(self, paragraph: str, fact: str, n: int, temperature: float) -> list[str]:
        """n raw continuations (whitespace-normalised), generated in batches of `batch`."""
        from transformers import LogitsProcessorList, StoppingCriteriaList

        from ..generation import SentenceEnd
        from ..kgw.processor import GreenListProcessor

        procs = None
        if self.token_cfg is not None:
            cached = getattr(self, "_processor", None)     # reused so the green-mask cache carries across calls
            if cached is None or cached.temperature != temperature:
                cached = self._processor = GreenListProcessor(self.token_cfg, temperature)
            procs = LogitsProcessorList([cached])
        enc = self.tokenizer(self.prompt(paragraph, fact), return_tensors="pt", add_special_tokens=False).to(self.device)
        plen = enc["input_ids"].shape[1]
        out: list[str] = []
        while len(out) < n:
            m = min(self.batch, n - len(out))
            gen = self.model.generate(
                **enc, do_sample=True, temperature=temperature, top_p=self.top_p,
                max_new_tokens=self.max_new_tokens(fact), min_new_tokens=4, num_return_sequences=m,
                repetition_penalty=self.repetition_penalty, pad_token_id=self.tokenizer.pad_token_id,
                logits_processor=procs,
                stopping_criteria=StoppingCriteriaList([SentenceEnd(self.tokenizer, plen)]))
            out += [" ".join(t.split()) for t in self.tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)]
        return out


def extract(raw: str) -> str:
    """First complete sentence of a raw continuation, '' when there is none."""
    from ..generation import first_sentence

    return first_sentence(raw, min_words=1)


class GroundedGenerator:
    """Online candidate generator for `semwm.core.generate_document` (one fact per call, round robin)."""

    def __init__(self, model, tokenizer, plan: RewritePlan, eval_encoder=None, min_similarity: float = 0.6,
                 temperature: float = 0.9, top_p: float = 0.95, repetition_penalty: float = 1.05,
                 seed: int | None = None, rewriter: FactRewriter | None = None, token_cfg=None):
        self.plan = plan
        self.rewriter = rewriter or FactRewriter(model, tokenizer, top_p, repetition_penalty, token_cfg=token_cfg)
        self.eval_encoder, self.min_similarity, self.temperature = eval_encoder, min_similarity, temperature
        self.reasons: Counter[str] = Counter()
        self._fact_of: dict[str, tuple[int, int]] = {}     # written sentence -> (block, fact)
        self._calls: Counter[int] = Counter()             # calls made for each chain position
        self._fact_vec: dict[tuple[int, int], np.ndarray] = {}
        if seed is not None:
            torch.manual_seed(seed)

    @property
    def filtered(self) -> int:
        return sum(self.reasons.values())

    def remaining(self, k: int, context: Sequence[str]) -> list[int]:
        j, _ = self.plan.locate(k)
        covered = {self._fact_of[s][1] for s in context[self.plan.offset[j]:k] if s in self._fact_of}
        return [f for f in range(len(self.plan.facts[j])) if f not in covered] or list(range(len(self.plan.facts[j])))

    def _similar(self, j: int, f: int, cands: list[str]) -> list[bool]:
        if self.eval_encoder is None or self.min_similarity <= 0 or not cands:
            return [True] * len(cands)
        if (j, f) not in self._fact_vec:
            self._fact_vec[(j, f)] = self.eval_encoder.encode([self.plan.facts[j][f]])[0]
        v = self._fact_vec[(j, f)]
        m = self.eval_encoder.encode(cands)
        sims = m @ v / np.maximum(np.linalg.norm(m, axis=1) * np.linalg.norm(v), 1e-12)
        return [bool(s >= self.min_similarity) for s in sims]

    def candidates(self, context: Sequence[str], n: int) -> list[str]:
        k = len(context)
        j, _ = self.plan.locate(k)
        rem = self.remaining(k, context)
        f = rem[self._calls[k] % len(rem)]
        self._calls[k] += 1
        written = list(context[self.plan.offset[j]:k])
        paragraph, fact = self.plan.sources[j], self.plan.facts[j][f]
        out = []
        for raw in self.rewriter.sample(paragraph, fact, n, self.temperature):
            c = extract(raw)
            reasons = candidate_reasons(c, paragraph, fact) if c or raw else ["empty"]
            if c == "" and raw:
                reasons = ["incomplete"]
            reasons = reasons or context_reasons(c, written)
            out.append("" if reasons else c)
            self.reasons.update(reasons[:1])
        keep = self._similar(j, f, [c for c in out if c])
        it = iter(keep)
        final = []
        for c in out:
            if c and not next(it):
                self.reasons["dissimilar"] += 1
                c = ""
            if c:
                self._fact_of[c] = (j, f)
            final.append(c)
        return final

    def fallback_text(self, index: int, written: list[str]) -> str:
        """No valid candidate within the cap: keep the source sentence of the first uncovered fact."""
        j, _ = self.plan.locate(index)
        f = self.remaining(index, written)[0]
        text = self.plan.facts[j][f]
        self._fact_of[text] = (j, f)
        return text
