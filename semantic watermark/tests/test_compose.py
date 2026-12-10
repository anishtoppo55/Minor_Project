import json

import numpy as np
import pytest

from semwm.encoders.sentence_encoder import HashingEncoder
from semwm.rewrite.compose import FilteredGenerator, compose_document, paragraphs
from semwm.rewrite.document_io import read_document
from semwm.rewrite.chain import chain_sentences
from semwm.rewrite.pipeline import RewriteConfig
from semwm.rewrite.verify import verify_file
from semwm.common.config import SemStampConfig

KEY = "compose-test-key-123"
WORDS = "amber birch cedar delta ember fable grove harbor island jasper kettle lantern meadow".split()


class Words:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def candidates(self, context, n):
        return [" ".join(self.rng.choice(WORDS, 6)).capitalize() + "." for _ in range(n)]


def cfg(**kw):
    return RewriteConfig(n_bits=4, margin=0.0, candidates_per_call=8, write_pdf=False, **kw)


def test_compose_writes_a_detectable_document(tmp_path):
    r = compose_document("Write a story.", tmp_path, KEY, make_generator=lambda seed: Words(seed),
                         encoder=HashingEncoder(32), cfg=cfg(), n_sentences=12, title="A Story", compare=True,
                         log=lambda m: None)
    assert r["sentences"] == 12 and r["checks"]["as_saved"]["detected"]
    assert r["checks"]["as_saved"]["evaluated_transitions"] == 11
    assert not r["checks"]["wrong_key"]["detected"]
    assert not r["checks"]["unwatermarked_same_prompt"]["detected"]
    docx = tmp_path / "generated.watermarked.docx"
    blocks = read_document(docx).blocks
    assert blocks[0].kind == "heading" and blocks[0].text == "A Story"
    assert sum(b.kind == "prose" for b in blocks) == 3                      # 12 sentences, 5 per paragraph
    assert chain_sentences(blocks) == [s for p in r["text"].split("\n\n") for s in __import__(
        "semwm.common.text", fromlist=["split_sentences"]).split_sentences(p)]
    assert verify_file(docx, KEY, HashingEncoder(32), cfg=SemStampConfig(n_bits=4))["checks"]["as_saved"]["detected"]
    saved = json.loads((tmp_path / "generated.watermarked.report.json").read_text())
    assert KEY not in json.dumps(saved) and (tmp_path / "generated.unwatermarked.txt").exists()


def test_filtered_generator_drops_bad_candidates():
    class Fixed:
        def candidates(self, context, n):
            return ["Too short.", "Two sentences are here. And here too.", "A perfectly fine sentence here.",
                    context[-1] if context else "Another fine sentence here."]

    g = FilteredGenerator(Fixed(), per_paragraph=5)
    out = g.candidates(["Existing sentence number one."], 4)
    assert out[:3] == ["", "", "A perfectly fine sentence here."] and out[3] == "" and g.filtered == 3


def test_compose_validates_input(tmp_path):
    with pytest.raises(ValueError):
        compose_document("  ", tmp_path, KEY, make_generator=lambda s: Words(), encoder=HashingEncoder(32), cfg=cfg())
    with pytest.raises(ValueError):
        compose_document("x", tmp_path, KEY, make_generator=lambda s: Words(), encoder=HashingEncoder(32), cfg=cfg(),
                         n_sentences=2)


def test_paragraph_grouping():
    assert paragraphs(["a.", "b.", "c."], 2) == ["a. b.", "c."]
