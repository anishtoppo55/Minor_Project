import json
from pathlib import Path

import numpy as np
import pytest

from semwm.common.config import ENCODER_PATH, SemStampConfig, key_to_int
from semwm.common.data_io import read_jsonl, write_jsonl
from semwm.core import generate_document
from semwm.semstamp import LSHPartition
from conftest import RandomSentenceGenerator


def test_same_seed_gives_identical_documents(encoder):
    p = LSHPartition(32, SemStampConfig(secret_key="k"))
    a = generate_document(RandomSentenceGenerator(7), encoder, p, 8)
    b = generate_document(RandomSentenceGenerator(7), encoder, p, 8)
    assert a.sentences == b.sentences
    c = generate_document(RandomSentenceGenerator(8), encoder, p, 8)
    assert a.sentences != c.sentences


def test_key_to_int_is_stable_and_none_keeps_official_constant():
    assert key_to_int("abc", 5) == key_to_int("abc", 5) != key_to_int("abd", 5)
    assert key_to_int(None, 15485863) == 15485863


def test_public_config_never_contains_the_key():
    d = SemStampConfig(secret_key="very-secret").public_dict()
    assert "very-secret" not in json.dumps(d)


def test_jsonl_roundtrip(tmp_path):
    rows = [{"a": 1, "t": "é ü"}, {"a": 2, "t": "x"}]
    write_jsonl(tmp_path / "x.jsonl", rows)
    assert read_jsonl(tmp_path / "x.jsonl") == rows


@pytest.mark.skipif(not Path(ENCODER_PATH).exists(), reason="SemStamp encoder not downloaded")
def test_real_encoder_shape_determinism_and_errors():
    from semwm.encoders.sentence_encoder import SentenceEncoder

    enc = SentenceEncoder(ENCODER_PATH)
    a = enc.encode(["Solar panels make electricity.", "The cat sat on the mat."])
    b = SentenceEncoder(ENCODER_PATH, cache=False).encode(["Solar panels make electricity.", "The cat sat on the mat."])
    assert a.shape == (2, 768) and np.isfinite(a).all()
    np.testing.assert_allclose(a, b, atol=1e-5)
    assert enc.encode([]).shape == (0, 768)
    with pytest.raises(ValueError):
        enc.encode(["fine", "  "])
