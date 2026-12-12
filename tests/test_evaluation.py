import numpy as np
import pandas as pd
import pytest

from semwm.evaluation.detection_metrics import robustness_retention, summarize_detection
from semwm.evaluation.latency_metrics import overhead_table
from semwm.evaluation.quality_metrics import repetition_rate, text_similarity


def synth(n=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for attack, shift in (("none", 4.0), ("reorder_30", 1.0)):
        for pid in range(n):
            for wm, mu in ((True, shift), (False, 0.0)):
                z = rng.normal(mu, 1.0)
                rows.append({"detector": "semstamp", "attack": attack, "boundary": "auto", "prompt_id": pid,
                             "z_score": z, "detected": z > 2.33, "watermarked": wm, "status": "ok", "evaluated": 9})
    return pd.DataFrame(rows)


def test_summary_has_expected_columns_and_ordering():
    df = synth()
    s = summarize_detection(df, calibration_prompts={p for p in range(20) if p % 2 == 0}, n_boot=100)
    none = s[s.attack == "none"].iloc[0]
    atk = s[s.attack == "reorder_30"].iloc[0]
    assert none.tpr > atk.tpr and none.auc > atk.auc
    assert none.tpr_boot_low <= none.tpr <= none.tpr_boot_high
    assert "cal_tpr@1%" in s and 0 <= none["cal_fpr@1%"] <= 0.2
    r = robustness_retention(s)
    assert r[r.attack == "none"].retention.iloc[0] == pytest.approx(1.0)
    assert r[r.attack == "reorder_30"].retention.iloc[0] < 1.0


def test_summary_handles_missing_class():
    df = synth()
    only_pos = df[df.watermarked]
    s = summarize_detection(only_pos, n_boot=10)
    assert s.n_neg.eq(0).all()


def test_overhead_table_aggregates():
    rows = [{"method": "semstamp", "generation_seconds": 10, "sentence_count": 10, "total_attempts": 50,
             "attempts_per_accepted_sentence": 5.5, "fallback_count": 0, "stopped_early": False},
            {"method": "semstamp", "generation_seconds": 20, "sentence_count": 10, "total_attempts": 70,
             "attempts_per_accepted_sentence": 7.7, "fallback_count": 1, "stopped_early": False}]
    t = overhead_table(rows)
    assert t.generation_seconds.iloc[0] == 15 and t.documents.iloc[0] == 2


def test_repetition_and_similarity(encoder):
    assert repetition_rate("a b c a b c a b c") > 0.3
    assert repetition_rate("a b") == 0.0
    assert text_similarity(encoder, "same text here", "same text here") == pytest.approx(1.0)
    assert np.isnan(text_similarity(encoder, "", "x"))
