"""Statistics for the repeated hybrid evaluation (scripts/run_hybrid_eval.py).

Rows come from many documents and repetitions (fresh key and seed each). Rows of one document are
correlated, so intervals that matter resample whole documents (`clustered_bootstrap`). The Wilson
interval treats every row as independent and is reported next to it for reference.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from semwm.common.stats import clustered_bootstrap, roc_auc, threshold_at_fpr, wilson_interval

P_FLOOR = 1e-300
MIN_GROUPS_FOR_BOOTSTRAP = 3


def p_to_score(p: float) -> float:
    """-log10(p): larger means more watermark evidence. Floored so p = 0 stays finite."""
    return -math.log10(max(float(p), P_FLOOR))


def _clean(ps: Sequence, groups: Sequence) -> tuple[list[float], list]:
    pairs = [(float(p), g) for p, g in zip(ps, groups) if p is not None and not (isinstance(p, float) and math.isnan(p))]
    return [p for p, _ in pairs], [g for _, g in pairs]


def detection_rate(ps: Sequence, groups: Sequence, alpha: float, n_boot: int = 2000, seed: int = 0) -> dict:
    """Share of rows with p <= alpha, with a Wilson interval and a document-clustered bootstrap interval."""
    ps, groups = _clean(ps, groups)
    n = len(ps)
    hits = sum(p <= alpha for p in ps)
    out = {"hits": hits, "n": n, "n_groups": len(set(groups)), "rate": hits / n if n else float("nan")}
    out["wilson_low"], out["wilson_high"] = wilson_interval(hits, n)
    if n and out["n_groups"] >= MIN_GROUPS_FOR_BOOTSTRAP:
        b = clustered_bootstrap([float(p <= alpha) for p in ps], groups, n_boot=n_boot, seed=seed)
        out["boot_low"], out["boot_high"] = b["low"], b["high"]
    else:
        out["boot_low"] = out["boot_high"] = float("nan")
    return out


def separation(pos_ps: Sequence, neg_ps: Sequence, fprs: Sequence[float] = (0.01, 0.05)) -> dict:
    """ROC-AUC and TPR at fixed FPR, with the threshold calibrated on the negatives' own p-values.

    A target FPR below 1 / n_negatives cannot be resolved; its entry is flagged `resolvable: False`
    (the threshold is then the largest negative score, i.e. an empirical FPR of 0).
    """
    pos = [p_to_score(p) for p in pos_ps if p is not None]
    neg = [p_to_score(p) for p in neg_ps if p is not None]
    out = {"n_pos": len(pos), "n_neg": len(neg), "auc": roc_auc(pos, neg), "at_fpr": {}}
    for f in fprs:
        if not neg or not pos:
            out["at_fpr"][f] = {"tpr": float("nan"), "threshold": float("nan"), "resolvable": False}
            continue
        t = threshold_at_fpr(neg, f)
        out["at_fpr"][f] = {"tpr": float(np.mean(np.asarray(pos) > t)), "threshold": t,
                            "empirical_fpr": float(np.mean(np.asarray(neg) > t)),
                            "resolvable": len(neg) * f >= 1}
    return out


def pct(x: float) -> str:
    return "n/a" if x is None or x != x else f"{x:.0%}"


def fmt_rate(d: dict) -> str:
    """'87% (13/15) [60%, 100%]' using the clustered interval when there are enough documents."""
    if not d["n"]:
        return "n/a"
    lo, hi = (d["boot_low"], d["boot_high"]) if d["boot_low"] == d["boot_low"] else (d["wilson_low"], d["wilson_high"])
    return f"{d['rate']:.0%} ({d['hits']}/{d['n']}) [{pct(lo)}, {pct(hi)}]"
