from pathlib import Path

import pytest

from semwm.common.config import GENERATOR_PATH
from semwm.rewrite.token_check import combined_p


def test_combined_p_math():
    assert combined_p(1e-4, 0.3) == pytest.approx(2e-4)
    assert combined_p(0.3, 1e-4) == pytest.approx(2e-4)
    assert combined_p(0.8, 0.9) == 1.0                       # clamped
    assert combined_p(None, 0.02) == 0.02 and combined_p(0.03, None) == 0.03
    assert combined_p(None, None) is None


def test_verify_file_reports_three_p_values(tmp_path, encoder):
    from semwm.rewrite.verify import verify_file

    doc = tmp_path / "d.md"
    doc.write_text("The sun rises in the east every day. Birds start singing at dawn. "
                   "People wake up and make breakfast. Children walk to school with friends. "
                   "Shops open their doors at nine. Buses fill up with workers heading downtown.\n")
    r = verify_file(doc, "verify-test-key-123456", encoder, mode="auto")
    m = r["marks"]
    assert set(m) >= {"p_token", "p_sentence", "p_combined"}
    assert m["p_sentence"] is not None
    if m["p_token"] is not None:
        assert m["p_combined"] == min(1.0, 2 * min(m["p_token"], m["p_sentence"]))
    # sentence mode keeps the original behavior
    r = verify_file(doc, "verify-test-key-123456", encoder)
    assert r["marks"]["p_token"] is None and r["marks"]["p_combined"] == r["marks"]["p_sentence"]
    with pytest.raises(ValueError):
        verify_file(doc, "verify-test-key-123456", encoder, mode="nope")


@pytest.mark.skipif(not (Path(GENERATOR_PATH) / "tokenizer.json").exists(), reason="generator tokenizer missing")
def test_scanner_best_region_finds_the_green_page():
    import sys

    from semwm.kgw.adapter import _ensure_parent_on_path, make_kgw_config
    from semwm.rewrite.token_check import load_light_tokenizer, region_summary

    _ensure_parent_on_path()
    from detect import WatermarkDetector
    from localize_pdf import Page, PdfWatermarkScanner
    from watermark import context_seed, get_green_mask_np

    tok, vocab = load_light_tokenizer()
    cfg = make_kgw_config(secret_key="scan-test-key-1234567", delta=2.0)
    import numpy as np

    rng = np.random.default_rng(0)
    width = cfg.context_width

    def plain(n):
        return [int(x) for x in rng.integers(0, 150_000, n)]

    def green_stream(n):
        ids = plain(width)
        while len(ids) < n:
            mask = get_green_mask_np(vocab, context_seed(tuple(ids[-width:]), cfg.secret_key, cfg.hash_mode),
                                     cfg.green_fraction)
            ids.append(int(rng.choice(np.flatnonzero(mask))))
        return ids

    def text(ids):
        return tok._tok.decode(ids)

    pages = [Page(text(plain(300)), "t"), Page(text(green_stream(300)), "t"), Page(text(plain(300)), "t")]
    scanner = PdfWatermarkScanner(WatermarkDetector(tok, vocab, cfg))
    scan = scanner.scan_pages(pages)
    reg = region_summary(scan)
    assert reg is not None and reg["page"] == 2 and reg["adjusted_p"] < 0.01 and reg["text"]


def test_mode_verdict_follows_the_marks():
    from semwm.rewrite.verify import mode_verdict

    sentence_bad = {"status": "ok", "p_value": 0.9, "alpha": 0.01, "detected": False, "valid_transitions": 2,
                    "evaluated_transitions": 9, "expected_ratio": 0.25}
    token_good = {"status": "ok", "p_value": 1e-9, "alpha": 0.01, "detected": True}
    checks = {"as_saved": sentence_bad, "token": token_good}
    assert mode_verdict(checks, "token", 0.01).startswith("WATERMARK DETECTED")
    assert mode_verdict(checks, "both", 0.01).startswith("WATERMARK DETECTED")
    assert mode_verdict(checks, "sentence", 0.01).startswith("NOT DETECTED")


def test_token_mode_headline_uses_token_p(tmp_path, encoder, monkeypatch):
    from semwm.rewrite import verify

    monkeypatch.setattr("semwm.rewrite.token_check.token_detect",
                        lambda *a, **k: {"status": "ok", "p_value": 0.5, "tokens_evaluated": 50,
                                         "green_ratio": 0.5, "alpha": 0.01, "detected": False})
    doc = tmp_path / "d.md"
    doc.write_text("The sun rises in the east every day. Birds start singing at dawn. "
                   "People wake up and make breakfast. Children walk to school with friends.\n")
    r = verify.verify_file(doc, "verify-test-key-123456", encoder, mode="token", roundtrips=("pdf",), scan_regions=False)
    assert "as_saved" in r["checks"] and "token" in r["checks"]
    assert r["verdict"].startswith(("NOT DETECTED", "INCONCLUSIVE"))
    assert r["marks"]["p_combined"] == 0.5


def test_headline_html_uses_combined_p():
    from semwm.app import headline_html

    r = {"mode": "auto", "checks": {"as_saved": {"status": "insufficient_evidence"}},
         "marks": {"p_token": 1e-9, "p_sentence": 0.9, "p_combined": 2e-9, "alpha": 0.01, "detected": True}}
    assert "Watermark detected" in headline_html(r)
