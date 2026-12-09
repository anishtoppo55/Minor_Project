import numpy as np
import pytest

from semwm.attacks import ATTACKS, apply_attack
from semwm.attacks import lexical, sentence_ops
from semwm.attacks.ocr_noise import character_error_rate, ocr_noise, word_error_rate
from semwm.common.text import normalize_text, split_sentences

SENTS = [f"This is sentence number {i}, and it has a second clause about topic {i}." for i in range(10)]


def rng(seed=0):
    return np.random.default_rng(seed)


def _wordnet_ok() -> bool:
    try:
        from nltk.corpus import wordnet

        wordnet.synsets("test")
        return True
    except (LookupError, OSError):
        return False


@pytest.mark.parametrize("name", sorted(ATTACKS))
def test_every_attack_is_deterministic_per_seed(name):
    if name.startswith("synonym") and not _wordnet_ok():
        pytest.skip("NLTK wordnet data not installed (run scripts/setup_assets.py)")
    a = apply_attack(name, SENTS, seed=3)
    b = apply_attack(name, SENTS, seed=3)
    assert a.text == b.text and a.text.strip()


def test_reorder_keeps_the_same_sentences_in_a_new_order():
    out = sentence_ops.reorder(SENTS, rng(), fraction=1.0)
    assert sorted(out) == sorted(SENTS) and out != SENTS


def test_delete_and_duplicate_change_counts():
    assert len(sentence_ops.delete(SENTS, rng(), 0.4)) == 6
    assert len(sentence_ops.delete(SENTS[:2], rng(), 0.9)) == 2          # keeps a minimum
    assert len(sentence_ops.duplicate(SENTS, rng(), 0.3)) == 13


def test_split_and_merge_change_sentence_count_consistently():
    s = sentence_ops.split(SENTS, rng(), 1.0)
    assert len(s) > len(SENTS) and all(x.endswith(".") for x in s)
    m = sentence_ops.merge(SENTS, rng(), 1.0)
    assert len(m) < len(SENTS)
    assert len(split_sentences(" ".join(m))) <= len(SENTS)


def test_oracle_boundaries_available_only_when_known():
    assert apply_attack("reorder_30", SENTS).sentences is not None
    assert apply_attack("ocr_sim_2", SENTS).sentences is None
    assert apply_attack("normalize", SENTS).sentences is None


def test_unknown_attack_raises():
    with pytest.raises(KeyError):
        apply_attack("nope", SENTS)


def test_synonym_replacement_changes_some_words_and_respects_rate():
    pytest.importorskip("nltk")
    try:
        out0 = lexical.synonym_replace(SENTS, rng(), 0.0)
        out = lexical.synonym_replace(["The quick brown fox jumps over the lazy dog near the river bank."] * 5, rng(), 1.0)
    except LookupError:
        pytest.skip("wordnet not installed")
    assert out0 == SENTS and any(o != "The quick brown fox jumps over the lazy dog near the river bank." for o in out)


def test_ocr_noise_rate_is_roughly_controlled():
    text = " ".join(["The committee reviewed the annual report and approved the proposal."] * 40)
    low = character_error_rate(text, ocr_noise(text, rng(), 0.01))
    high = character_error_rate(text, ocr_noise(text, rng(), 0.08))
    assert 0 < low < high < 0.5


def test_error_rates():
    assert character_error_rate("abcd", "abcd") == 0.0
    assert character_error_rate("abcd", "abxd") == 0.25
    assert word_error_rate("a b c d", "a x c") == 0.5
    assert character_error_rate("", "x") == 1.0


def test_normalize_text():
    assert normalize_text("It\u2019s  \u201cfine\u201d \n ok") == 'It\'s "fine" ok'
