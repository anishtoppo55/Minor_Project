"""Statistics shared by all detectors and experiments.

Detection decisions come from an exact binomial test on valid transitions.
Evaluation uses ROC-AUC, TPR at a fixed FPR with the threshold taken from a
separate negative (calibration) set, Wilson intervals, and a prompt-clustered
bootstrap because several documents can come from one prompt.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from scipy.stats import binom


def z_score(n_valid: int, n: int, lmbd: float) -> float:
    """Official SemStamp statistic: (valid - lmbd*n) / sqrt(n*lmbd*(1-lmbd))."""
    if n <= 0:
        return 0.0
    return (n_valid - lmbd * n) / math.sqrt(n * lmbd * (1.0 - lmbd))


def binomial_p_value(n_valid: int, n: int, p: float) -> float:
    """P(X >= n_valid) for X ~ Binomial(n, p). Returns 1.0 when n == 0."""
    if n <= 0:
        return 1.0
    return float(binom.sf(n_valid - 1, n, p))


def roc_auc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """Rank-based AUC with ties counted as half. NaN if either class is empty."""
    pos = np.asarray(positives, dtype=float)
    neg = np.asarray(negatives, dtype=float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (pos.size * neg.size))


def threshold_at_fpr(negatives: Sequence[float], fpr: float) -> float:
    """Smallest threshold t such that the share of negatives with score > t is <= fpr."""
    neg = np.sort(np.asarray(negatives, dtype=float))
    if neg.size == 0:
        raise ValueError("need at least one negative score")
    allowed = int(math.floor(fpr * neg.size))
    # Scores strictly above the (size - allowed - 1)-th value are flagged.
    return float(neg[neg.size - allowed - 1])


def tpr_at_fpr(positives: Sequence[float], negatives_calibration: Sequence[float], fpr: float,
               negatives_test: Sequence[float] | None = None) -> dict:
    """TPR on `positives` with the threshold fixed on a separate calibration set."""
    t = threshold_at_fpr(negatives_calibration, fpr)
    pos = np.asarray(positives, dtype=float)
    out = {"threshold": t, "target_fpr": fpr, "tpr": float((pos > t).mean()) if pos.size else float("nan")}
    if negatives_test is not None and len(negatives_test):
        out["test_fpr"] = float((np.asarray(negatives_test, dtype=float) > t).mean())
    return out


def classification_metrics(flags_pos: Sequence[bool], flags_neg: Sequence[bool]) -> dict:
    tp = int(np.sum(flags_pos)); fn = len(flags_pos) - tp
    fp = int(np.sum(flags_neg)); tn = len(flags_neg) - fp
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp and precision == precision and recall == recall else (
        0.0 if tp + fp + fn else float("nan"))
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "tpr": recall,
            "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "precision": precision, "recall": recall, "f1": f1}


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    from scipy.stats import norm

    z = norm.ppf(0.5 + confidence / 2)
    phat = successes / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def clustered_bootstrap(values: Sequence[float], groups: Sequence, statistic: Callable[[np.ndarray], float] = np.mean,
                        n_boot: int = 2000, seed: int = 0, confidence: float = 0.95) -> dict:
    """Bootstrap that resamples whole groups (prompts), not individual rows."""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    if values.size == 0:
        return {"estimate": float("nan"), "low": float("nan"), "high": float("nan"), "n_groups": 0}
    unique = np.unique(groups)
    members = [values[groups == g] for g in unique]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(len(unique), size=len(unique))
        stats[b] = statistic(np.concatenate([members[i] for i in pick]))
    lo, hi = np.quantile(stats, [(1 - confidence) / 2, 1 - (1 - confidence) / 2])
    return {"estimate": float(statistic(values)), "low": float(lo), "high": float(hi), "n_groups": int(len(unique))}
