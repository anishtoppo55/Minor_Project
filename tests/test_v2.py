import numpy as np
import pytest
import torch

from calibrated import detect_calibrated
from config import WatermarkConfig
from detect import detect_token_ids, scan_windows
from generate import entropy_deltas
from watermark import context_seed, get_green_mask_np

V = 2_000


def _green_sequence(n, cfg, rng, start=None):
    """Random tokens, each chosen from the green list of its context."""
    ids = list(start) if start is not None else list(rng.integers(0, V, cfg.context_width))
    for _ in range(n):
        seed = context_seed(ids[-cfg.context_width:], cfg.secret_key, cfg.hash_mode)
        mask = get_green_mask_np(V, seed, cfg.green_fraction)
        ids.append(int(rng.choice(np.flatnonzero(mask))))
    return ids


def test_ordered_mode_matches_v0_seed():
    ctx = [5, 9, 11, 2]
    assert context_seed(ctx, "k") == context_seed(ctx, "k", "ordered")


def test_min_mode_ignores_order_and_unrelated_tokens():
    ctx = [5, 9, 11, 2]
    seed = context_seed(ctx, "k", "min")
    assert context_seed(ctx[::-1], "k", "min") == seed
    winner = min(ctx, key=lambda t: context_seed([t], "k"))
    replaced = [winner] + [t + 1000 for t in ctx if t != winner]
    if all(context_seed([t], "k") > seed for t in replaced if t != winner):
        assert context_seed(replaced, "k", "min") == seed
    assert context_seed(ctx, "other", "min") != seed


def test_single_token_min_equals_ordered():
    assert context_seed([7], "k", "min") == context_seed([7], "k", "ordered")


def test_invalid_hash_mode_rejected():
    with pytest.raises(ValueError):
        WatermarkConfig(hash_mode="nope")
    with pytest.raises(ValueError):
        context_seed([1], "k", "nope")
    with pytest.raises(ValueError):
        WatermarkConfig(entropy_ref=-1.0)


def test_min_mode_roundtrip_detects_and_survives_a_local_edit():
    cfg = WatermarkConfig(secret_key="t", context_width=4, hash_mode="min")
    ids = _green_sequence(300, cfg, np.random.default_rng(1))
    assert detect_token_ids(ids, V, cfg)["green_ratio"] == 1.0
    assert detect_calibrated(ids, V, cfg)["watermark_detected"]
    # Wrong hash mode on the same text must not look watermarked.
    ordered = WatermarkConfig(secret_key="t", context_width=4, hash_mode="ordered")
    assert not detect_token_ids(ids, V, ordered)["watermark_detected"]
    # Swapping two neighbours changes few seeds under min-hash.
    edited = list(ids)
    edited[100], edited[101] = edited[101], edited[100]
    assert detect_token_ids(edited, V, cfg)["green_ratio"] > 0.9


def test_scan_finds_planted_watermarked_stretch():
    cfg = WatermarkConfig(secret_key="t", context_width=4)
    rng = np.random.default_rng(2)
    human_a = list(rng.integers(0, V, 400))
    marked = _green_sequence(150, cfg, rng, start=human_a[-4:])[4:]
    human_b = list(rng.integers(0, V, 400))
    doc = human_a + marked + human_b
    whole = detect_token_ids(doc, V, cfg)
    scan = scan_windows(doc, V, cfg, window=100, stride=25)
    assert scan["watermark_detected"]
    assert scan["best_window"]["green_ratio"] > 0.95
    assert 380 <= scan["best_window"]["start"] <= 560
    assert scan["p_value"] < 1e-10
    assert whole["green_ratio"] < scan["best_window"]["green_ratio"]


def test_scan_does_not_flag_unwatermarked_text():
    cfg = WatermarkConfig(secret_key="t", context_width=4)
    hits = 0
    for seed in range(20):
        doc = list(np.random.default_rng(100 + seed).integers(0, V, 600))
        hits += scan_windows(doc, V, cfg, window=100, stride=25)["watermark_detected"]
    assert hits == 0


def test_scan_handles_short_and_empty_input():
    cfg = WatermarkConfig(secret_key="t", context_width=4)
    assert scan_windows([1, 2, 3], V, cfg)["watermark_detected"] is False
    short = _green_sequence(30, cfg, np.random.default_rng(3))
    assert scan_windows(short, V, cfg, window=100)["windows_tested"] == 1
    with pytest.raises(ValueError):
        scan_windows(short, V, cfg, window=0)


def test_entropy_deltas_off_by_default():
    logits = torch.randn(3, 50)
    cfg = WatermarkConfig(delta=2.0)
    assert torch.equal(entropy_deltas(logits, 1.0, cfg), torch.full((3, 1), 2.0))


def test_entropy_threshold_skips_confident_steps():
    peaked = torch.full((1, 50), -20.0)
    peaked[0, 0] = 20.0
    flat = torch.zeros(1, 50)
    cfg = WatermarkConfig(delta=2.0, entropy_threshold=1.0)
    assert entropy_deltas(peaked, 1.0, cfg).item() == 0.0
    assert entropy_deltas(flat, 1.0, cfg).item() == 2.0


def test_entropy_ref_scales_delta():
    flat = torch.zeros(1, 50)  # entropy = ln 50 ~= 3.91
    cfg = WatermarkConfig(delta=2.0, entropy_ref=2 * np.log(50))
    assert entropy_deltas(flat, 1.0, cfg).item() == pytest.approx(1.0, rel=1e-5)
