import math

from evaluate_semstamp import c4_acceptance_masks, philox_first_word, reference_boundaries, split_at, transition_score


def test_philox_matches_random123_zero_vector():
    assert philox_first_word(0, 0) == 0x6627E8D5


def test_c4_masks_score_the_transition_from_the_first_sentence():
    masks = c4_acceptance_masks()
    assert len(masks) == 8
    assert all(len(mask) == 2 for mask in masks)
    assert transition_score([0], masks)["z"] is None
    score = transition_score([0, 2, 5, 4], masks)
    assert score["transitions"] == 3
    assert score["green"] == 3
    assert math.isclose(score["z"], 3)


def test_reference_boundaries_keeps_ocr_errors_and_native_whitespace():
    recognized = "Tbe cat sat  Still seated.\nA bird left."
    cuts = reference_boundaries(["The cat sat.", "Still seated.", "A bird left."], recognized)
    segments = split_at(recognized, cuts)
    assert [piece.strip() for piece in segments] == ["Tbe cat sat", "Still seated.", "A bird left."]
    assert "".join(segments) == recognized
