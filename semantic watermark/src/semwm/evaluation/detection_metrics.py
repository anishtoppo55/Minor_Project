"""Aggregate per-document detection records into the metrics from the plan.

Input is a DataFrame with one row per (document, detector, transformation):
    detector, generated_by, attack, boundary, prompt_id, z_score, p_value, detected, watermarked
`watermarked` is True for documents made by the detector's own method (positives)
and False for normal documents (negatives). Wrong-key documents are scored separately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.stats import (classification_metrics, clustered_bootstrap, roc_auc, threshold_at_fpr,
                            wilson_interval)


def summarize_detection(records: pd.DataFrame, calibration_prompts: set | None = None,
                        target_fprs: tuple[float, ...] = (0.01, 0.05), n_boot: int = 1000) -> pd.DataFrame:
    """One row per (detector, attack, boundary).

    Calibrated thresholds come from negatives on `calibration_prompts` under no attack and are
    applied to *test* prompts (the rest). With few prompts the 1% threshold is simply the largest
    calibration negative; read it as coarse.
    """
    rows = []
    prompts_all = set(records["prompt_id"].unique())
    calib = calibration_prompts if calibration_prompts is not None else set()
    test_prompts = prompts_all - calib if calib else prompts_all
    for (det, attack, boundary), grp in records.groupby(["detector", "attack", "boundary"]):
        pos = grp[grp.watermarked]
        neg = grp[~grp.watermarked]
        row = {"detector": det, "attack": attack, "boundary": boundary, "n_pos": len(pos), "n_neg": len(neg)}
        if len(pos) == 0 or len(neg) == 0:
            rows.append(row)
            continue
        cm = classification_metrics(pos.detected.tolist(), neg.detected.tolist())
        row.update({k: cm[k] for k in ("tpr", "fpr", "precision", "recall", "f1")})
        lo, hi = wilson_interval(cm["tp"], len(pos))
        row["tpr_wilson_low"], row["tpr_wilson_high"] = lo, hi
        boot = clustered_bootstrap(pos.detected.astype(float).values, pos.prompt_id.values, n_boot=n_boot)
        row["tpr_boot_low"], row["tpr_boot_high"] = boot["low"], boot["high"]
        row["auc"] = roc_auc(pos.z_score.values, neg.z_score.values)
        row["mean_z_pos"], row["mean_z_neg"] = pos.z_score.mean(), neg.z_score.mean()
        row["mean_evaluated"] = grp["evaluated"].mean() if "evaluated" in grp else float("nan")
        row["insufficient_rate_pos"] = (pos.status != "ok").mean() if "status" in pos else float("nan")
        # Threshold calibrated on untouched negatives of the calibration prompts, applied to test prompts.
        base = records[(records.detector == det) & (records.attack == "none") & (records.boundary == boundary)
                       & (~records.watermarked) & (records.prompt_id.isin(calib))] if calib else None
        if base is not None and len(base):
            for f in target_fprs:
                t = threshold_at_fpr(base.z_score.values, f)
                tp = pos[pos.prompt_id.isin(test_prompts)]
                tn = neg[neg.prompt_id.isin(test_prompts)]
                row[f"cal_tpr@{int(f * 100)}%"] = float((tp.z_score > t).mean()) if len(tp) else float("nan")
                row[f"cal_fpr@{int(f * 100)}%"] = float((tn.z_score > t).mean()) if len(tn) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def robustness_retention(summary: pd.DataFrame) -> pd.DataFrame:
    """TPR after attack divided by TPR with no attack, reported next to the attack's FPR."""
    base = summary[summary.attack == "none"].set_index(["detector", "boundary"])["tpr"]
    out = summary.copy()
    out["tpr_none"] = [base.get((d, b), np.nan) for d, b in zip(out.detector, out.boundary)]
    out["retention"] = out["tpr"] / out["tpr_none"].replace(0, np.nan)
    return out
