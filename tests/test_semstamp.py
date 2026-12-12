import numpy as np
import pytest

from semwm.common.config import SemStampConfig
from semwm.core import chance_rate, detect_from_embeddings, detect_sentences
from semwm.semstamp import LSHPartition


def make(dim=32, **kw):
    return LSHPartition(dim, SemStampConfig(**kw))


def test_official_hyperplanes_are_nearpy_draws():
    p = make()
    expected = np.random.RandomState(1234).randn(3, 32)
    np.testing.assert_array_equal(p.normals, expected)


def test_signature_bit_order_matches_official_string_to_int():
    p = make()
    emb = np.random.default_rng(0).standard_normal((50, 32))
    bits = ["".join("1" if x > 0.0 else "0" for x in p.normals @ e) for e in emb]
    assert p.states(emb).tolist() == [int(b, 2) for b in bits]


def test_signature_is_deterministic_and_in_range():
    p = make()
    emb = np.random.default_rng(1).standard_normal((20, 32))
    assert p.states(emb).tolist() == p.states(emb).tolist()
    assert p.states(emb).min() >= 0 and p.states(emb).max() < 8


def test_margin_rejects_points_near_a_hyperplane():
    p = make(margin=0.1)
    n = p.normals[0]
    on_plane = np.random.default_rng(2).standard_normal(32)
    on_plane -= on_plane @ n / (n @ n) * n          # exactly on hyperplane 0
    far = np.random.default_rng(3).standard_normal(32)
    ok = p.margin_ok(np.stack([on_plane, far]))
    assert not ok[0]
    assert make(margin=0.0).margin_ok(np.stack([on_plane, far])).all()


def test_valid_set_size_determinism_and_key_dependence():
    p = make(secret_key="k1")
    sets = [p.valid_states(s) for s in range(8)]
    assert all(len(v) == 2 for v in sets) and all(v <= set(range(8)) for v in sets)
    assert sets == [make(secret_key="k1").valid_states(s) for s in range(8)]
    other = [make(secret_key="k2").valid_states(s) for s in range(8)]
    assert other != sets
    assert chance_rate(p) == 0.25


def test_config_validation():
    with pytest.raises(ValueError):
        SemStampConfig(lmbd=1.5)
    with pytest.raises(ValueError):
        SemStampConfig(n_bits=1, lmbd=0.2)      # int(2*0.2) == 0 valid signatures
    with pytest.raises(ValueError):
        SemStampConfig(fallback="ignore")


def _valid_chain(encoder, partition, n, seed=0):
    """Build n sentences whose transitions are all valid by searching random sentences."""
    rng = np.random.default_rng(seed)
    sents = [f"seed sentence {seed}."]
    prev = int(partition.states(encoder.encode(sents))[0])
    while len(sents) < n:
        cand = f"candidate {int(rng.integers(10**9))} text."
        emb = encoder.encode([cand])
        st = int(partition.states(emb)[0])
        if st in partition.valid_states(prev) and partition.margin_ok(emb)[0]:
            sents.append(cand)
            prev = st
    return sents


def test_all_valid_chain_is_detected(encoder):
    p = make(secret_key="k")
    sents = _valid_chain(encoder, p, 12)
    r = detect_sentences(sents, encoder, p)
    assert r["valid_transitions"] == r["evaluated_transitions"] == 11
    assert r["detected"] and r["p_value"] == pytest.approx(0.25 ** 11)
    assert r["z_score"] == pytest.approx((11 - 2.75) / np.sqrt(11 * 0.1875))


def test_wrong_key_does_not_detect(encoder):
    sents = _valid_chain(encoder, make(secret_key="right"), 12)
    wrong = [detect_sentences(sents, encoder, make(secret_key=f"wrong{i}"))["detected"] for i in range(20)]
    assert sum(wrong) <= 2


def test_random_text_false_positive_rate_is_low(encoder):
    p = make(secret_key="k")
    rng = np.random.default_rng(5)
    hits = 0
    for d in range(200):
        sents = [f"doc {d} sentence {int(rng.integers(10**9))}." for _ in range(10)]
        hits += detect_sentences(sents, encoder, p, alpha=0.01)["detected"]
    assert hits <= 8  # expected about 2 of 200; allow slack for dependence between transitions


def test_short_text_is_insufficient_evidence(encoder):
    p = make(secret_key="k")
    r = detect_sentences(_valid_chain(encoder, p, 3), encoder, p)
    assert r["status"] == "insufficient_evidence" and not r["detected"]
    assert detect_sentences([], encoder, p)["status"] == "no_sentences"
    assert detect_sentences(["only one sentence."], encoder, p)["evaluated_transitions"] == 0


def test_detection_ignores_first_sentence(encoder):
    p = make(secret_key="k")
    sents = _valid_chain(encoder, p, 8)
    r1 = detect_sentences(sents, encoder, p)
    r2 = detect_sentences(["completely different opening sentence."] + sents[1:], encoder, p)
    # Changing sentence 0 changes the mask for sentence 1 only.
    assert r2["evaluated_transitions"] == r1["evaluated_transitions"]
    assert r2["valid_transitions"] >= r1["valid_transitions"] - 1


def test_detect_from_embeddings_matches_sentence_path(encoder):
    p = make(secret_key="k")
    sents = _valid_chain(encoder, p, 9)
    a = detect_sentences(sents, encoder, p)
    b = detect_from_embeddings(encoder.encode(sents), p)
    assert a["valid_transitions"] == b["valid_transitions"] and a["p_value"] == b["p_value"]
