import numpy as np
import pytest

from semwm.common.config import SemStampConfig
from semwm.core import detect_sentences, generate_document
from semwm.semstamp import LSHPartition


class FixedGenerator:
    def __init__(self, outputs):
        self.outputs, self.i = outputs, 0

    def candidates(self, context, n):
        out = [self.outputs[(self.i + j) % len(self.outputs)] for j in range(n)]
        self.i += n
        return out


def test_watermarked_generation_is_detected_and_logged(encoder, generator):
    p = LSHPartition(32, SemStampConfig(secret_key="k"))
    res = generate_document(generator, encoder, p, n_sentences=10, candidates_per_call=8)
    assert len(res.sentences) == 10 and not res.stopped_early and res.fallback_count == 0
    assert detect_sentences(res.sentences, encoder, p)["detected"]
    s = res.summary()
    assert s["total_attempts"] == res.total_attempts >= 10
    # Roughly 1 / (0.25 * margin pass rate) candidates are needed per sentence.
    assert 2 <= s["attempts_per_accepted_sentence"] <= 15
    accepted = [a for a in res.attempts if a.accepted]
    assert len(accepted) == 10
    assert all(a.in_valid_set and a.margin_ok for a in accepted[1:])


def test_control_generation_accepts_first_candidate(encoder, generator):
    res = generate_document(generator, encoder, None, n_sentences=6)
    assert len(res.sentences) == 6 and res.total_attempts == 6


def test_max_trials_fallback_accept_is_flagged(encoder):
    p = LSHPartition(32, SemStampConfig(secret_key="k", max_trials=5, fallback="accept"))
    # One repeated sentence: after the seed sentence it can never be a new valid state half the time.
    gen = FixedGenerator(["Same sentence again and again."])
    res = generate_document(gen, encoder, p, n_sentences=4, max_trials=5, fallback="accept", candidates_per_call=2)
    assert len(res.sentences) == 4
    assert res.fallback_count >= 1
    assert any(a.fallback for a in res.attempts)


def test_max_trials_fallback_stop_ends_document(encoder):
    p = LSHPartition(32, SemStampConfig(secret_key="k"))
    res = generate_document(FixedGenerator(["Same sentence again and again."]), encoder, p, n_sentences=8,
                            max_trials=4, fallback="stop", candidates_per_call=2)
    assert res.stopped_early and len(res.sentences) < 8 and res.fallback_count == 1


def test_empty_candidates_are_counted_and_never_accepted(encoder):
    p = LSHPartition(32, SemStampConfig(secret_key="k"))
    gen = FixedGenerator(["", "  ", "A usable sentence number one.", "Another usable sentence here."])
    res = generate_document(gen, encoder, p, n_sentences=2, max_trials=30, candidates_per_call=4)
    assert all(s.strip() for s in res.sentences)
    assert res.summary()["empty_candidates"] >= 1


def test_invalid_fallback_rejected(encoder, generator):
    with pytest.raises(ValueError):
        generate_document(generator, encoder, None, 3, fallback="ignore")


def test_generator_that_returns_nothing_stops_cleanly(encoder):
    class Empty:
        def candidates(self, context, n):
            return [""] * n

    res = generate_document(Empty(), encoder, None, 5, max_trials=100, candidates_per_call=4, max_empty_calls=3)
    assert res.sentences == [] and res.stopped_early and res.stop_reason == "no_usable_candidates"
    assert res.total_attempts <= 13   # stops after 3 empty calls, not after max_trials


def test_stop_reason_recorded_for_trial_cap(encoder):
    p = LSHPartition(32, SemStampConfig(secret_key="k"))
    res = generate_document(FixedGenerator(["Same sentence again and again."]), encoder, p, 8,
                            max_trials=4, fallback="stop", candidates_per_call=2)
    assert res.stop_reason == "max_trials"


class _Tok:
    def __init__(self, texts):
        self.texts = texts

    def batch_decode(self, ids, skip_special_tokens=True):
        return self.texts


@pytest.mark.parametrize("text,stop", [
    ("The model is Qwen2.", False),                 # a decimal is still being written
    ("The model is Qwen2.5 and it", False),
    ("Bias of exactly +2.", False),
    ("We use it, e.g. for tests", False),           # abbreviation, not a sentence end
    ("See Fig. 2 and Smith et al. for more", False),
    ("This is one sentence. And", True),            # next sentence has started
    ("Short. Next one here", True),
])
def test_sentence_end_does_not_stop_inside_numbers(text, stop):
    import torch
    from semwm.generation import SentenceEnd

    crit = SentenceEnd(_Tok([text]), prompt_len=0)
    assert bool(crit(torch.zeros((1, 3), dtype=torch.long), None)[0]) is stop


def test_splitter_keeps_abbreviations_and_decimals_inside_sentences():
    from semwm.common.text import split_sentences

    assert split_sentences("We use it, e.g. for tests. Then more.") == ["We use it, e.g. for tests.", "Then more."]
    assert split_sentences("See Fig. 2 for details. Smith et al. agree.") == ["See Fig. 2 for details.", "Smith et al. agree."]
    assert split_sentences("It costs 2.5 dollars. Next one.") == ["It costs 2.5 dollars.", "Next one."]
