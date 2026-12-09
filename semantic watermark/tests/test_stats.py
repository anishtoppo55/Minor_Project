import math

import numpy as np
import pytest

from semwm.common.stats import (binomial_p_value, classification_metrics, clustered_bootstrap, roc_auc,
                                threshold_at_fpr, tpr_at_fpr, wilson_interval, z_score)


def test_z_score_matches_official_formula():
    assert z_score(7, 7, 0.25) == pytest.approx((7 - 1.75) / math.sqrt(7 * 0.25 * 0.75))
    assert z_score(0, 0, 0.25) == 0.0


def test_binomial_p_value_exact():
    assert binomial_p_value(4, 4, 0.25) == pytest.approx(0.25 ** 4)
    assert binomial_p_value(0, 5, 0.25) == pytest.approx(1.0)
    assert binomial_p_value(0, 0, 0.25) == 1.0


def test_roc_auc_cases():
    assert roc_auc([3, 4], [1, 2]) == 1.0
    assert roc_auc([1, 2], [3, 4]) == 0.0
    assert roc_auc([1, 1], [1, 1]) == 0.5
    assert math.isnan(roc_auc([], [1]))


def test_threshold_at_fpr_controls_false_positives():
    neg = np.arange(100.0)
    t = threshold_at_fpr(neg, 0.05)
    assert (neg > t).mean() <= 0.05
    t0 = threshold_at_fpr(neg, 0.0)
    assert (neg > t0).sum() == 0
    with pytest.raises(ValueError):
        threshold_at_fpr([], 0.01)


def test_tpr_at_fpr_uses_separate_calibration_set():
    # With 20 calibration negatives and a 5% target, one may be flagged: threshold = 18.
    out = tpr_at_fpr([25, 26, 7], np.arange(20.0), 0.05, negatives_test=[1, 2, 30])
    assert out["threshold"] == 18.0
    assert out["tpr"] == pytest.approx(2 / 3) and out["test_fpr"] == pytest.approx(1 / 3)


def test_classification_metrics():
    m = classification_metrics([True, True, False], [False, False, True, False])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 3)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)


def test_wilson_interval_contains_estimate():
    lo, hi = wilson_interval(8, 10)
    assert lo < 0.8 < hi and 0 <= lo and hi <= 1
    assert all(math.isnan(x) for x in wilson_interval(0, 0))


def test_clustered_bootstrap_resamples_groups():
    values = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=float)
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    out = clustered_bootstrap(values, groups, n_boot=300, seed=1)
    assert out["estimate"] == 0.5 and out["n_groups"] == 4 and out["low"] <= 0.5 <= out["high"]
    # Perfectly correlated groups give a wider interval than the same data treated as independent.
    indep = clustered_bootstrap(values, np.arange(8), n_boot=300, seed=1)
    assert (out["high"] - out["low"]) >= (indep["high"] - indep["low"]) - 1e-9
