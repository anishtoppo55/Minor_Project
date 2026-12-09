"""Conditional tests for the fixed-size green lists used by the V0 generator."""

from collections import Counter, defaultdict
from functools import reduce
from math import gcd
from typing import Iterator, Sequence

import numpy as np
from scipy.stats import binom, hypergeom, norm

from config import WatermarkConfig
from watermark import context_seed, get_green_mask_np, green_list_size


def _context_pmf(weights: tuple[int, ...], vocab_size: int, green_size: int) -> np.ndarray:
    """Weighted green count for the distinct followers of one context."""
    if min(weights) == max(weights):
        weight = weights[0]
        counts = np.arange(len(weights) + 1)
        pmf = np.zeros(sum(weights) + 1)
        pmf[::weight] = hypergeom.pmf(counts, vocab_size, green_size, len(weights))
        return pmf

    # State indexes [number of green followers, weighted green count].
    state = np.ones((1, 1))
    for seen, weight in enumerate(weights):
        rows, columns = state.shape
        chance_green = np.clip((green_size - np.arange(rows)) / (vocab_size - seen), 0, 1)
        next_state = np.zeros((rows + 1, columns + weight))
        next_state[:-1, :columns] = state * (1 - chance_green[:, None])
        next_state[1:, weight:] += state * chance_green[:, None]
        state = next_state
    return state.sum(axis=0)


def green_count_pmf(
    context_weights: Sequence[tuple[int, ...]], vocab_size: int, green_size: int
) -> np.ndarray:
    """PMF under independent uniform fixed-size masks, conditional on token counts."""
    if vocab_size < 1 or not 0 <= green_size <= vocab_size:
        raise ValueError("green_size must be between zero and vocab_size")
    singleton_counts: Counter[int] = Counter()
    total = np.ones(1)
    for weights in context_weights:
        if not weights or len(weights) > vocab_size or min(weights) < 1:
            raise ValueError("each context needs positive weights for 1 to vocab_size distinct tokens")
        if len(weights) == 1:
            singleton_counts[weights[0]] += 1
        else:
            total = np.convolve(total, _context_pmf(weights, vocab_size, green_size))

    for weight, count in singleton_counts.items():
        pmf = np.zeros(count * weight + 1)
        pmf[::weight] = binom.pmf(np.arange(count + 1), count, green_size / vocab_size)
        total = np.convolve(total, pmf)

    return total / total.sum()


def upper_tails(pmf: np.ndarray) -> np.ndarray:
    """Tail at each possible integer score, including the score itself."""
    return np.minimum(1, pmf[::-1].cumsum()[::-1])


def discrete_union_bound(tails: Sequence[np.ndarray], min_p: float | np.ndarray) -> np.ndarray:
    """Bound the chance that any component p-value is at most min_p."""
    masses = []
    for tail in tails:
        index = np.searchsorted(-tail, -min_p, side="left")
        masses.append(np.append(tail, 0)[index])
    return np.minimum(1, np.sum(masses, axis=0))


def count_weightings(
    counts: Sequence[tuple[int, ...]],
) -> Iterator[tuple[str, tuple[tuple[int, ...], ...], int]]:
    """Yield capped weights normalized so proportional scores share one test."""
    max_count = max(map(max, counts), default=1)
    for name, cap in (("unique", 1), ("cap_two", 2), ("full", max_count)):
        weights = tuple(tuple(min(cap, count) for count in group) for group in counts)
        scale = reduce(gcd, (weight for group in weights for weight in group), 0) or 1
        normalized = tuple(tuple(weight // scale for weight in group) for group in weights)
        yield name, normalized, scale


def detect_calibrated(
    token_ids: Sequence[int], vocab_size: int, wm_cfg: WatermarkConfig, alpha: float | None = None
) -> dict:
    """Score full, deduplicated and cap-two counts with one pass over the masks.

    The combined p-value adjusts for all distinct weightings tried on the document.
    """
    alpha = float(norm.sf(wm_cfg.z_threshold)) if alpha is None else alpha
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if vocab_size < 1:
        raise ValueError("vocab_size must be positive")

    width = wm_cfg.context_width
    counts: dict[int, Counter[int]] = defaultdict(Counter)
    for i in range(width, len(token_ids)):
        token = int(token_ids[i])
        if not 0 <= token < vocab_size:
            raise ValueError(f"token id {token} outside vocabulary of size {vocab_size}")
        # Group by the effective seed: identical seeds share one green list, which
        # also covers order-insensitive hash modes where different contexts collide.
        seed = context_seed(token_ids[i - width:i], wm_cfg.secret_key, wm_cfg.hash_mode)
        counts[seed][token] += 1

    greens = []
    for seed, followers in counts.items():
        mask = get_green_mask_np(vocab_size, seed, wm_cfg.green_fraction)
        greens.append(tuple(bool(mask[token]) for token in followers))

    green_size = green_list_size(vocab_size, wm_cfg.green_fraction)
    scores = {}
    trials = {}
    tails = []
    multiplicities = [tuple(followers.values()) for followers in counts.values()]
    for name, weights, scale in count_weightings(multiplicities):
        if weights not in trials:
            observed = sum(
                weight for group, flags in zip(weights, greens)
                for weight, is_green in zip(group, flags) if is_green
            )
            tail = upper_tails(green_count_pmf(weights, vocab_size, green_size))
            tails.append(tail)
            trials[weights] = observed, sum(map(sum, weights)), float(tail[observed])
        observed, total_weight, p_value = trials[weights]
        scores[name] = {
            "weighted_green_count": scale * observed,
            "total_weight": scale * total_weight,
            "p_value": p_value,
        }

    min_p = min(score["p_value"] for score in scores.values())
    p_value = float(discrete_union_bound(tails, min_p))
    return {
        "tokens_evaluated": scores["full"]["total_weight"],
        "unique_contexts": len(counts),
        "unique_context_token_pairs": scores["unique"]["total_weight"],
        "expected_ratio": green_size / vocab_size,
        "scores_tested": len(trials),
        "scores": scores,
        "bonferroni_p_value": min(1.0, len(trials) * min_p),
        "p_value": p_value,
        "alpha": alpha,
        "watermark_detected": p_value <= alpha,
    }
