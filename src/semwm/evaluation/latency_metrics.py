"""Cost metrics: wall time, candidate attempts, fallbacks, peak memory."""

from __future__ import annotations

import resource
import time
from contextlib import contextmanager

import pandas as pd


@contextmanager
def timer(store: dict, key: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        store[key] = store.get(key, 0.0) + time.perf_counter() - t0


def peak_rss_mb() -> float:
    """Peak resident memory of this process in MB (Linux reports KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def overhead_table(generation_rows: list[dict]) -> pd.DataFrame:
    """Per-method averages from per-document generation records."""
    df = pd.DataFrame(generation_rows)
    if df.empty:
        return df
    agg = {"generation_seconds": "mean", "sentence_count": "mean"}
    for col in ("total_attempts", "attempts_per_accepted_sentence", "rejected_invalid_state", "rejected_margin",
                "empty_candidates", "fallback_count"):
        if col in df:
            agg[col] = "mean"
    out = df.groupby("method").agg(agg).reset_index()
    out["documents"] = df.groupby("method").size().values
    if "stopped_early" in df:
        out["stopped_early_rate"] = df.groupby("method")["stopped_early"].mean().values
    return out
