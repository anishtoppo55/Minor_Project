from pathlib import Path

import pytest

from semwm.app import Settings, check_upload, checks_table, sentences_html, verdict_html
from semwm.common.config import ENCODER_PATH, EVAL_ENCODER_PATH


def test_check_upload_rejects_bad_files(tmp_path):
    with pytest.raises(ValueError):
        check_upload(None)
    bad = tmp_path / "x.exe"; bad.write_bytes(b"x")
    with pytest.raises(ValueError):
        check_upload(str(bad))
    ok = tmp_path / "x.md"; ok.write_text("hello")
    assert check_upload(str(ok)) == ok


def test_verdict_and_sentence_rendering_escape_text():
    check = {"status": "ok", "detected": True, "valid_transitions": 9, "evaluated_transitions": 10,
             "expected_ratio": 0.25, "p_value": 1e-5, "z_score": 4.7, "alpha": 0.01}
    out = verdict_html(check, "<b>doc</b>")
    assert "Watermark detected" in out and "&lt;b&gt;doc&lt;/b&gt;" in out
    assert "Inconclusive" in verdict_html({"status": "insufficient_evidence", "evaluated_transitions": 2})
    rows = [{"sentence": "First <one>.", "region": 1, "valid": None}, {"sentence": "Second.", "region": 3, "valid": True}]
    html = sentences_html(rows)
    assert "First &lt;one&gt;." in html and "#d7f5df" in html


def test_checks_table_labels():
    rows = checks_table({"as_saved": {"valid_transitions": 3, "evaluated_transitions": 5, "p_value": 0.1,
                                      "detected": False},
                         "attack:reorder_30": {"valid_transitions": 2, "evaluated_transitions": 5, "p_value": 0.3,
                                               "detected": False},
                         "ocr": {"status": "skipped"}})
    assert rows[0][0] == "Watermarked file (as saved)" and rows[1][0] == "Attack: reorder_30" and len(rows) == 2


def test_default_settings_are_the_demo_settings():
    s = Settings()
    assert (s.n_bits, s.lmbd, s.margin) == (4, 0.25, 0.0)


@pytest.mark.skipif(not (Path(ENCODER_PATH).exists() and Path(EVAL_ENCODER_PATH).exists()),
                    reason="encoders not downloaded")
def test_engine_check_on_a_plain_document(tmp_path):
    from semwm.app import Engine

    engine = Engine("app-test-key-123456", device="cpu", workdir=str(tmp_path))
    doc = tmp_path / "d.md"
    doc.write_text("# Title\n\nThe sun rises in the east every day. Birds start singing at dawn. "
                   "People wake up and make breakfast. Children walk to school with friends. "
                   "Shops open their doors at nine.\n")
    r = engine.check(str(doc), 4, 0.25, 0.01)
    assert r["checks"]["as_saved"]["evaluated_transitions"] == 4
    assert len(r["sentences"]) == 5 and r["sentences"][0]["valid"] is None
    assert "app-test-key" not in str(r)
    with pytest.raises(ValueError):
        Engine("short")


def test_key_file_roundtrip_and_validation(tmp_path):
    from semwm.keys import generate_key, key_file_name, key_file_text, key_id, parse_key_text, validate_key

    key = generate_key()
    assert len(key) == 43 and generate_key() != key
    text = key_file_text(key)
    assert parse_key_text(text) == key and f"Fingerprint: {key_id(key)}" in text
    assert key_file_name(key) == f"semwm-key-{key_id(key)}.txt"
    assert parse_key_text("  my-own-long-key-123  \n") == "my-own-long-key-123"
    for bad in ("short", "has a space inside it", "# only a comment\n", ""):
        with pytest.raises(ValueError):
            parse_key_text(bad)
    with pytest.raises(ValueError):
        validate_key("x" * 600)
    # The CLI reads the same file format.
    from semwm.rewrite.cli import load_key

    f = tmp_path / key_file_name(key)
    f.write_text(text)
    assert load_key(str(f)) == key


def test_key_id_matches_reports():
    from semwm.keys import key_id
    from semwm.rewrite.verify import key_id as report_key_id

    assert key_id("abcdefghijklmnop") == report_key_id("abcdefghijklmnop")


@pytest.mark.skipif(not (Path(ENCODER_PATH).exists() and Path(EVAL_ENCODER_PATH).exists()),
                    reason="encoders not downloaded")
def test_engine_without_server_key_uses_request_keys(tmp_path):
    from semwm.app import Engine

    engine = Engine(None, device="cpu", workdir=str(tmp_path))
    doc = tmp_path / "d.md"
    doc.write_text("The sun rises in the east every day. Birds start singing at dawn. People wake up and make "
                   "breakfast. Children walk to school with friends. Shops open their doors at nine.\n")
    with pytest.raises(ValueError, match="No key set"):
        engine.check(str(doc), 4, 0.25, 0.01)
    a = engine.check(str(doc), 4, 0.25, 0.01, key="first-user-key-123")
    b = engine.check(str(doc), 4, 0.25, 0.01, key="second-user-key-456")
    assert a["key_id"] != b["key_id"] and engine.key_id is None


def test_token_delta_validation_and_defaults():
    from semwm.app import validate_token_delta

    s = Settings()
    assert s.mark == "both" and s.token_delta == 2.0
    assert validate_token_delta("2.5") == 2.5
    for bad in (0.1, 6, "x", None):
        with pytest.raises(ValueError):
            validate_token_delta(bad)


def test_marks_table_has_three_rows_and_region_callout():
    from semwm.app import best_region_html, marks_table

    r = {"marks": {"p_token": 1e-6, "p_sentence": 0.2, "p_combined": 2e-6, "alpha": 0.01},
         "checks": {"token": {"tokens_evaluated": 120, "green_ratio": 0.7},
                    "as_saved": {"valid_transitions": 3, "evaluated_transitions": 10}},
         "best_region": {"page": 3, "adjusted_p": 1e-5, "candidate_count": 40, "significant": True,
                         "text": "<b>x</b>"}}
    rows = marks_table(r)
    assert [x[0] for x in rows] == ["Token mark", "Sentence mark", "Combined (2 x smaller p)"]
    assert [x[3] for x in rows] == ["yes", "no", "yes"]
    out = best_region_html(r)
    assert "page 3" in out and "&lt;b&gt;" in out and best_region_html({}) == ""
    assert marks_table({"marks": {}, "checks": {}})[0][2] == "n/a"


def test_spotify_example_marks_b_not_a():
    from semwm.app import PARTH_EXAMPLE_KEY, spotify_example

    r = spotify_example()
    assert PARTH_EXAMPLE_KEY
    assert r["B"]["marks"]["detected"] and not r["A"]["marks"]["detected"]


def test_bury_example_finds_target_page(tmp_path):
    from semwm.app import bury_example

    path, report, truth = bury_example(tmp_path, pages=12)
    assert path.exists() and truth["page_count"] == 12
    assert report["best_region"]["page"] == truth["target_page"]


def test_mark_selector_validation():
    from semwm.app import CHECK_CHOICES, MARK_CHOICES, validate_mark

    assert [v for _, v in MARK_CHOICES] == ["both", "sentence", "token"]
    assert [v for _, v in CHECK_CHOICES][0] == "auto"
    for good in ("both", "sentence", "token"):
        assert validate_mark(good) == good
    assert validate_mark("auto", allow_auto=True) == "auto"
    for bad in ("auto", "x", None, True):
        with pytest.raises(ValueError):
            validate_mark(bad)


@pytest.mark.skipif(not (Path(ENCODER_PATH).exists() and Path(EVAL_ENCODER_PATH).exists()),
                    reason="encoders not downloaded")
@pytest.mark.parametrize("mode", ["auto", "sentence", "token", "both"])
def test_engine_check_accepts_every_mark_mode(tmp_path, mode):
    from semwm.app import Engine

    engine = Engine("test-key-for-modes-123", device="cpu", workdir=str(tmp_path))
    doc = tmp_path / "plain.txt"
    doc.write_text(" ".join(f"Sentence number {i} talks about the weather in town." for i in range(12)),
                   encoding="utf-8")
    r = engine.check(str(doc), 4, 0.25, 0.01, mode=mode)
    assert r["mode"] == mode


@pytest.mark.skipif(not (Path(ENCODER_PATH).exists() and Path(EVAL_ENCODER_PATH).exists()),
                    reason="encoders not downloaded")
def test_engine_check_rejects_unknown_mode(tmp_path):
    from semwm.app import Engine

    engine = Engine("test-key-for-modes-123", device="cpu", workdir=str(tmp_path))
    doc = tmp_path / "plain.txt"
    doc.write_text("One sentence here. Another one there.", encoding="utf-8")
    with pytest.raises(ValueError):
        engine.check(str(doc), 4, 0.25, 0.01, mode="nope")
