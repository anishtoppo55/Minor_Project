from itertools import combinations, product

import numpy as np
import pytest
from scipy.stats import binom

from calibrated import detect_calibrated, discrete_union_bound, green_count_pmf, upper_tails
from config import WatermarkConfig
from detect import detect_token_ids


@pytest.mark.parametrize("green_size", [0, 1, 3, 5])
def test_weighted_pmf_matches_exhaustive_masks(green_size):
    vocab_size = 5
    weights_by_context = [(1, 2, 3), (2, 2), (1,), (1,)]
    masks = list(combinations(range(vocab_size), green_size))
    counts = [
        sum(weights[token] for weights, green in zip(weights_by_context, assignment)
            for token in green if token < len(weights))
        for assignment in product(masks, repeat=len(weights_by_context))
    ]
    expected = np.bincount(counts, minlength=13) / len(counts)
    np.testing.assert_allclose(green_count_pmf(weights_by_context, vocab_size, green_size), expected)


def test_distinct_contexts_recover_binomial_and_one_effective_test():
    cfg = WatermarkConfig(secret_key="test", context_width=1, green_fraction=0.3)
    tokens = list(range(12))
    result = detect_calibrated(tokens, 13, cfg)
    v0 = detect_token_ids(tokens, 13, cfg)
    n = v0["tokens_evaluated"]
    g = v0["green_tokens"]
    assert result["scores_tested"] == 1
    assert result["scores"]["full"]["weighted_green_count"] == g
    assert result["p_value"] == pytest.approx(binom.sf(g - 1, n, 3 / 13))


def test_repeating_one_pair_cannot_turn_one_hit_into_decisive_evidence():
    cfg = WatermarkConfig(secret_key="test", context_width=1)
    token = next(i for i in range(13) if detect_token_ids([i, i], 13, cfg)["green_tokens"] == 1)
    tokens = [token] * 200
    result = detect_calibrated(tokens, 13, cfg, alpha=0.01)
    assert detect_token_ids(tokens, 13, cfg)["watermark_detected"]
    assert result["scores_tested"] == 1
    assert result["unique_context_token_pairs"] == 1
    assert result["scores"]["full"]["weighted_green_count"] == 199
    assert result["scores"]["full"]["p_value"] == pytest.approx(6 / 13)
    assert not result["watermark_detected"]


def test_short_input_returns_no_evidence():
    result = detect_calibrated([1, 2, 3], 13, WatermarkConfig())
    assert result["tokens_evaluated"] == 0
    assert result["p_value"] == 1
    assert not result["watermark_detected"]


def test_discrete_combination_controls_size_over_all_joint_mask_outcomes():
    vocab_size, green_size = 5, 2
    weights = ((3, 1, 2), (4, 1))
    masks = list(combinations(range(vocab_size), green_size))
    draws = list(product(masks, repeat=len(weights)))
    tails, pvalues = [], []
    for cap in (1, 2, 4):
        groups = [tuple(min(cap, value) for value in group) for group in weights]
        tail = upper_tails(green_count_pmf(groups, vocab_size, green_size))
        hits = [sum(group[token] for group, green in zip(groups, draw)
                    for token in green if token < len(group)) for draw in draws]
        tails.append(tail)
        pvalues.append(tail[hits])
    min_p = np.minimum.reduce(pvalues)
    adjusted = discrete_union_bound(tails, min_p)
    bonferroni = np.minimum(1, len(tails) * min_p)
    assert np.all(adjusted <= bonferroni + 1e-12)
    assert np.any(adjusted < bonferroni - 1e-12)
    for alpha in np.unique(adjusted):
        assert np.mean(adjusted <= alpha) <= alpha + 1e-12
