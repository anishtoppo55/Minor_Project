from collections import Counter

import numpy as np
import pytest

from calibrated import detect_calibrated
from config import WatermarkConfig
from roundtrip_detect import candidate_texts, context_token_counts, rank_minimum, score_document_groups


def test_rank_uses_shared_rows_and_conservative_ties():
    pvalues = np.array([[0.2, 0.8], [0.8, 0.2], [0.1, 0.9], [0.5, 0.6]])
    assert rank_minimum(pvalues) == 0.75
    ranks = [rank_minimum(np.roll(pvalues, -i, axis=0)) for i in range(len(pvalues))]
    for cutoff in sorted(set(ranks)):
        assert np.mean(np.asarray(ranks) <= cutoff) <= cutoff


def test_duplicate_views_collapse_and_counter_matches_existing_detector():
    ids = [0, 1, 2, 0, 1, 3, 0, 1, 2]
    cfg = WatermarkConfig(secret_key="unit-test", context_width=2)
    counts = context_token_counts(ids, cfg.context_width)
    reverse_counts = Counter(dict(reversed(list(counts.items()))))
    variants = {"raw": counts, "same_evidence": reverse_counts}
    results = score_document_groups({"multi": variants, "single": {"raw": counts}},
                                    8, cfg, 1023, np.random.default_rng(29))
    scored = results["multi"]
    existing = detect_calibrated(ids, 8, cfg)
    assert scored["views_tested"] == 1
    assert scored["raw_full_green_tokens"] == existing["scores"]["full"]["weighted_green_count"]
    assert scored["view_p_values"]["raw"] == pytest.approx(existing["scores"]["unique"]["p_value"])
    assert scored["joint_randomization"] == results["single"]["joint_randomization"]


def test_empty_views_cannot_produce_evidence():
    variants = {"raw": Counter(), "layout": Counter()}
    scores = score_document_groups({"document": variants}, 8, WatermarkConfig(),
                                   31, np.random.default_rng(29))["document"]
    assert scores["views_tested"] == 1
    assert all(scores[method] == 1 for method in ("uncorrected_minimum", "discrete_union", "joint_randomization"))


def test_reflow_preserves_paragraphs_and_keeps_raw_text_available():
    raw = "A hyphen-\r\nated term.\r\n\r\nNext   paragraph."
    views = candidate_texts({"raw": raw, "layout": "A hyphenated term.\n\nNext paragraph."})
    assert views["raw"] == raw
    assert views["reflow"] == "A hyphen- ated term.\n\nNext paragraph."
    assert views["dehyphenated"] == "A hyphenated term. Next paragraph."
