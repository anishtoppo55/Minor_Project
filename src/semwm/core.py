"""Method-independent semantic watermark logic.

SemStamp (LSH) and k-SemStamp (k-means) differ only in how a sentence
embedding becomes a discrete *state* and how the previous state selects the set
of valid next states. Both follow the same loop:

    state_0 = state(first sentence)               # the "prompt" sentence
    each later sentence must land in valid_states(state_{t-1})

Generation rejection-samples candidate sentences until they are valid and
pass the margin check; detection counts valid transitions and tests the
count against the chance rate.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import numpy as np

from .common.stats import binomial_p_value, z_score


class Partition(Protocol):
    name: str
    n_states: int
    lmbd: float

    def states(self, embeddings: np.ndarray) -> np.ndarray: ...
    def margin_ok(self, embeddings: np.ndarray) -> np.ndarray: ...
    def valid_states(self, previous_state: int) -> frozenset[int]: ...


def chance_rate(partition: Partition) -> float:
    """Exact probability that a random state is valid (int(n*lmbd)/n)."""
    return len(partition.valid_states(0)) / partition.n_states


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
def detect_from_embeddings(embeddings: np.ndarray, partition: Partition, alpha: float = 0.01,
                           min_transitions: int = 4) -> dict:
    """Score a document given one embedding per sentence.

    The first sentence only seeds the chain (as the prompt does in the official
    detector), so a document of n sentences has n - 1 scored transitions.
    """
    n_sent = int(len(embeddings))
    if n_sent == 0:
        return _empty_result(alpha, "no_sentences")
    states = [int(s) for s in partition.states(embeddings)]
    valid_flags = [states[i] in partition.valid_states(states[i - 1]) for i in range(1, n_sent)]
    n = len(valid_flags)
    k = int(sum(valid_flags))
    p0 = chance_rate(partition)
    z = z_score(k, n, p0)
    p = binomial_p_value(k, n, p0)
    enough = n >= min_transitions
    return {
        "method": partition.name,
        "sentence_count": n_sent,
        "evaluated_transitions": n,
        "valid_transitions": k,
        "valid_ratio": k / n if n else 0.0,
        "expected_ratio": p0,
        "z_score": z,
        "p_value": p,
        "alpha": alpha,
        "detected": bool(enough and p <= alpha),
        "status": "ok" if enough else "insufficient_evidence",
        "states": states,
    }


def _empty_result(alpha: float, status: str) -> dict:
    return {"method": None, "sentence_count": 0, "evaluated_transitions": 0, "valid_transitions": 0,
            "valid_ratio": 0.0, "expected_ratio": float("nan"), "z_score": 0.0, "p_value": 1.0,
            "alpha": alpha, "detected": False, "status": status, "states": []}


def detect_sentences(sentences: Sequence[str], encoder, partition: Partition, alpha: float = 0.01,
                     min_transitions: int = 4) -> dict:
    sentences = [s for s in sentences if s and s.strip()]
    if not sentences:
        return _empty_result(alpha, "no_sentences")
    return detect_from_embeddings(encoder.encode(sentences), partition, alpha, min_transitions)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
class CandidateGenerator(Protocol):
    def candidates(self, context: Sequence[str], n: int) -> list[str]:
        """Return n candidate next sentences (empty string = unusable candidate)."""


@dataclass
class Attempt:
    sentence_index: int
    trial: int
    sentence: str
    state: int | None
    in_valid_set: bool | None
    margin_ok: bool | None
    accepted: bool
    fallback: bool = False


@dataclass
class GenerationResult:
    sentences: list[str]
    attempts: list[Attempt] = field(default_factory=list)
    fallback_count: int = 0
    stopped_early: bool = False
    stop_reason: str = ""
    seconds: float = 0.0
    encode_seconds: float = 0.0

    @property
    def total_attempts(self) -> int:
        return len(self.attempts)

    @property
    def attempts_per_sentence(self) -> float:
        accepted = max(1, len(self.sentences) - 1)  # first sentence is unconstrained
        return self.total_attempts / accepted

    def summary(self) -> dict:
        constrained = [a for a in self.attempts if a.state is not None]
        return {
            "sentence_count": len(self.sentences),
            "total_attempts": self.total_attempts,
            "attempts_per_accepted_sentence": self.attempts_per_sentence,
            "rejected_invalid_state": sum(1 for a in constrained if a.margin_ok and not a.in_valid_set),
            "rejected_margin": sum(1 for a in constrained if a.margin_ok is False),
            "empty_candidates": sum(1 for a in self.attempts if not a.sentence.strip()),
            "fallback_count": self.fallback_count,
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "generation_seconds": self.seconds,
            "encode_seconds": self.encode_seconds,
        }


def generate_document(generator: CandidateGenerator, encoder, partition: Partition | None, n_sentences: int,
                      max_trials: int = 100, fallback: str = "accept", candidates_per_call: int = 4,
                      max_empty_calls: int = 3,
                      fallback_text: Callable[[int, list[str]], str] | None = None,
                      progress: Callable[[int, "GenerationResult"], None] | None = None,
                      mode: str = "sentence") -> GenerationResult:
    """Generate `n_sentences` sentences; `partition=None` gives an unwatermarked control.

    Every candidate is recorded. After `max_trials` failures for one sentence the
    configured fallback is applied and counted: "accept" keeps the last usable
    candidate (flagged as a fallback), "stop" ends the document early.

    `fallback_text(index, sentences_so_far)` supplies a replacement sentence when no
    usable candidate exists at all (document rewriting passes the source sentence),
    so the document is completed instead of stopped. Those sentences are flagged too.
    `progress(index, result)` is called after each accepted sentence.

    `mode` is "sentence" (default), "token" or "both". The token mark is carried by the candidates
    themselves (the generator was built with a token config), so "sentence" and "both" run the same
    SemStamp selection. "token" skips selection: the first usable candidate is accepted.
    """
    if mode not in ("sentence", "token", "both"):
        raise ValueError("mode must be 'sentence', 'token' or 'both'")
    if mode == "token":
        partition = None
    if fallback not in ("accept", "stop"):
        raise ValueError("fallback must be 'accept' or 'stop'")
    t0 = time.time()
    result = GenerationResult(sentences=[])
    prev_state: int | None = None
    empty_streak = 0

    def use_fallback(index: int, trial: int, text: str) -> None:
        nonlocal prev_state
        state = int(partition.states(encoder.encode([text]))[0]) if partition is not None else None
        valid = None if partition is None or index == 0 else state in partition.valid_states(prev_state)
        result.attempts.append(Attempt(index, trial, text, state, valid, None, True, fallback=True))
        result.sentences.append(text)
        prev_state = state

    while len(result.sentences) < n_sentences:
        index = len(result.sentences)
        trial = 0
        last_usable: tuple[str, int | None] | None = None
        accepted = False
        while not accepted:
            cands = generator.candidates(result.sentences, candidates_per_call)
            if not cands:
                cands = [""]
            usable = [c for c in cands if c and c.strip()]
            empty_streak = 0 if usable else empty_streak + 1
            if empty_streak >= max_empty_calls:
                result.attempts += [Attempt(index, trial + 1 + i, c or "", None, None, None, False) for i, c in enumerate(cands)]
                trial += len(cands)
                if fallback_text is not None:
                    result.fallback_count += 1
                    use_fallback(index, trial, fallback_text(index, list(result.sentences)))
                    empty_streak = 0
                    accepted = True
                    break
                result.stopped_early, result.stop_reason = True, "no_usable_candidates"
                break
            states = margins = None
            if partition is not None and usable and index > 0:
                te = time.time()
                emb = encoder.encode(usable)
                states = partition.states(emb)
                margins = partition.margin_ok(emb)
                result.encode_seconds += time.time() - te
            ui = 0
            for cand in cands:
                trial += 1
                if not cand or not cand.strip():
                    result.attempts.append(Attempt(index, trial, cand or "", None, None, None, False))
                elif partition is None or index == 0:
                    # Control text, or the unconstrained seed sentence of a watermarked document.
                    st = int(partition.states(encoder.encode([cand]))[0]) if partition is not None else None
                    result.attempts.append(Attempt(index, trial, cand, st, None, None, True))
                    result.sentences.append(cand)
                    prev_state = st
                    accepted = True
                    break
                else:
                    state = int(states[ui]); m_ok = bool(margins[ui]); ui += 1
                    valid = state in partition.valid_states(prev_state)
                    last_usable = (cand, state)
                    ok = valid and m_ok
                    result.attempts.append(Attempt(index, trial, cand, state, valid, m_ok, ok))
                    if ok:
                        result.sentences.append(cand)
                        prev_state = state
                        accepted = True
                        break
                if trial >= max_trials:
                    break
            if accepted or result.stopped_early:
                break
            if trial >= max_trials:
                result.fallback_count += 1
                if fallback == "accept" and last_usable is not None:
                    cand, state = last_usable
                    result.attempts.append(Attempt(index, trial, cand, state, False, None, True, fallback=True))
                    result.sentences.append(cand)
                    prev_state = state
                    break
                if fallback_text is not None:
                    use_fallback(index, trial, fallback_text(index, list(result.sentences)))
                    break
                result.stopped_early, result.stop_reason = True, "max_trials"
                break
        if result.stopped_early:
            break
        if progress is not None:
            progress(len(result.sentences) - 1, result)
    result.seconds = time.time() - t0
    return result
