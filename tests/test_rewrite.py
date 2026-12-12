import json
import shutil

import numpy as np
import pytest

from semwm.encoders.sentence_encoder import HashingEncoder
from semwm.rewrite.chain import chain_from_text, chain_sentences, is_scorable
from semwm.rewrite.document_io import Block, read_document, write_docx
from semwm.rewrite.grounded import (GroundedGenerator, candidate_reasons, context_reasons, make_plan,
                                    numbers)
from semwm.rewrite.pipeline import RewriteConfig, assemble, watermark_file
from semwm.rewrite.verify import key_id, verify_file

KEY = "test-secret-key-123"
WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa "
         "quebec romeo sierra tango uniform victor whiskey xray yankee zulu").split()

PARAS = [
    "Solar panels convert sunlight into electricity. The cells are made of silicon. "
    "An inverter changes direct current into alternating current. Efficiency falls when panels get hot.",
    "Batteries store energy for the evening. Modern lithium cells last about ten years. "
    "Prices have dropped sharply over the last decade.",
]


def make_docx(path):
    from docx import Document

    doc = Document()
    doc.add_heading("Home Solar Power", level=1)
    doc.add_paragraph(PARAS[0])
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Panel", "400 W"
    doc.add_heading("Storage", level=2)
    doc.add_paragraph(PARAS[1])
    doc.add_paragraph("")
    doc.save(str(path))
    return path


class FakeGenerator:
    """Random letter-only sentences; ignores the plan's source text."""

    def __init__(self, seed=0, empty=False):
        self.rng = np.random.default_rng(seed)
        self.empty = empty
        self.filtered = 0

    def candidates(self, context, n):
        if self.empty:
            return [""] * n
        return [" ".join(self.rng.choice(WORDS, 6)).capitalize() + "." for _ in range(n)]


# ---------------------------------------------------------------- chain and filters
def test_scorable_rule():
    assert is_scorable("This has four words.")
    assert not is_scorable("Too short.")
    assert not is_scorable("No end punctuation here at all")
    assert is_scorable('He said "this is fine."')


def test_candidate_filters():
    src = "The plant produced 40 tonnes in 2021. Output rose."
    assert candidate_reasons("The plant made 40 tonnes in 2021.", src) == []
    assert candidate_reasons("The plant made 45 tonnes in 2021.", src) == ["new_number"]
    assert "not_single" in candidate_reasons("Two sentences here. And another one here.", src)
    assert candidate_reasons("Short one.", src) == ["short"]
    assert candidate_reasons("", src) == ["empty"]
    assert "copy" in candidate_reasons("The plant produced 40 tonnes in 2021!", src, "The plant produced 40 tonnes in 2021.")
    assert "copy" not in candidate_reasons("The plant made 40 tonnes in 2021.", src, "The plant produced 40 tonnes in 2021.")
    assert context_reasons("The plant made 40 tonnes.", ["The plant made 40 tonnes."]) == ["repeat"]
    assert context_reasons("The plant made 40 tonnes.", []) == []
    assert numbers("1,200 units and 3.5 kg") == {"1200", "3.5"}


def test_plan_locate_and_targets():
    plan = make_plan(PARAS)
    assert plan.targets == [4, 3] and plan.total == 7
    assert plan.facts[1][0] == "Batteries store energy for the evening."
    assert plan.locate(0) == (0, 0) and plan.locate(3) == (0, 3) and plan.locate(4) == (1, 0)


# ---------------------------------------------------------------- document IO
def test_docx_read_classifies_blocks(tmp_path):
    doc = read_document(make_docx(tmp_path / "in.docx"))
    kinds = [b.kind for b in doc.blocks]
    assert kinds.count("prose") == 2 and kinds.count("heading") == 2
    assert chain_sentences(doc.blocks)[0] == "Solar panels convert sunlight into electricity."


def test_docx_in_place_rewrite_keeps_structure(tmp_path):
    from docx import Document

    src = read_document(make_docx(tmp_path / "in.docx"))
    new = [Block("prose", "Rewritten paragraph text goes here.", b.index, b.style) if b.kind == "prose" else b
           for b in src.blocks]
    out = write_docx(src, new, tmp_path / "out.docx")
    d = Document(str(out))
    assert d.paragraphs[0].text == "Home Solar Power" and d.paragraphs[0].style.name == "Heading 1"
    assert d.tables[0].cell(0, 1).text == "400 W"
    assert sum(p.text == "Rewritten paragraph text goes here." for p in d.paragraphs) == 2


def test_markdown_inline_keeps_paths_and_identifiers(tmp_path):
    md = tmp_path / "b.md"
    md.write_text("Numbers come from `experiments/*.csv` and the green_fraction value, with **bold** text.\n")
    assert read_document(md).blocks[0].text == (
        "Numbers come from experiments/*.csv and the green_fraction value, with bold text.")


def test_markdown_and_text_readers(tmp_path):
    md = tmp_path / "a.md"
    md.write_text("# Title\n\nFirst paragraph has **bold** words and a [link](http://x).\nIt wraps here.\n\n"
                  "- A list item that is a full sentence.\n- short\n\n```\ncode line here.\n```\n")
    blocks = read_document(md).blocks
    assert blocks[0].kind == "heading" and blocks[0].text == "Title"
    assert blocks[1].text == "First paragraph has bold words and a link. It wraps here."
    assert [b.kind for b in blocks if b.text == "A list item that is a full sentence."] == ["prose"]
    assert all(b.kind != "prose" for b in blocks if "code" in b.text)
    txt = tmp_path / "a.txt"
    txt.write_text("Heading Line\nThis is a wrapped para-\ngraph with words.\n\nSecond one is here too.\n")
    tb = read_document(txt).blocks
    assert tb[0].kind == "heading" and tb[1].text == "This is a wrapped paragraph with words."


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="poppler not installed")
def test_pdf_reader(tmp_path):
    from semwm.documents.docx_pdf import text_to_pdf

    pdf = text_to_pdf("\n".join(PARAS), tmp_path / "a.pdf")
    assert chain_sentences(read_document(pdf).blocks) == chain_from_text(" ".join(PARAS))


def test_unsupported_format(tmp_path):
    (tmp_path / "x.rtf").write_text("x")
    with pytest.raises(ValueError):
        read_document(tmp_path / "x.rtf")


# ---------------------------------------------------------------- pipeline
def run(tmp_path, gen, **cfg):
    enc = HashingEncoder(32)
    return watermark_file(make_docx(tmp_path / "in.docx"), tmp_path / "out", KEY, make_generator=lambda plan: gen,
                          encoder=enc, eval_encoder=enc, cfg=RewriteConfig(write_pdf=False, **cfg), log=lambda m: None)


def test_watermark_file_detects_output_and_not_controls(tmp_path):
    r = run(tmp_path, FakeGenerator(1), candidates_per_call=8)
    assert r["checks"]["as_saved"]["detected"]
    assert r["checks"]["as_saved"]["evaluated_transitions"] == 6
    assert not r["checks"]["source_document"]["detected"]
    assert not r["checks"]["wrong_key"]["detected"]
    assert r["generation"]["fallback_count"] == 0
    for suffix in (".watermarked.docx", ".watermarked.txt", ".watermarked.report.json", ".watermarked.review.md"):
        assert (tmp_path / "out" / f"in{suffix}").exists()
    saved = json.loads((tmp_path / "out" / "in.watermarked.report.json").read_text())
    assert KEY not in json.dumps(saved) and saved["key_id"] == key_id(KEY)


def test_verify_reads_saved_file(tmp_path):
    run(tmp_path, FakeGenerator(2), candidates_per_call=8)
    enc = HashingEncoder(32)
    out = tmp_path / "out" / "in.watermarked.docx"
    assert verify_file(out, KEY, enc)["checks"]["as_saved"]["detected"]
    assert not verify_file(out, "another-secret-key", enc)["checks"]["as_saved"]["detected"]
    assert verify_file(out, KEY, enc)["verdict"].startswith("WATERMARK DETECTED")


def test_generator_with_no_usable_candidates_falls_back_to_source(tmp_path):
    r = run(tmp_path, FakeGenerator(empty=True), candidates_per_call=8, max_trials=16)
    assert r["generation"]["fallback_count"] == 7           # every sentence, including the seed
    assert r["generation"]["constrained_fallbacks"] == 6 and r["generation"]["fallback_rate"] == 1.0
    assert not r["generation"]["stopped_early"]
    text = (tmp_path / "out" / "in.watermarked.txt").read_text()
    assert "Solar panels convert sunlight into electricity." in text


def test_assemble_keeps_non_prose_blocks():
    blocks = [Block("heading", "H"), Block("prose", "a b c d."), Block("other", ""), Block("prose", "e f g h.")]
    plan = make_plan(["a b c d.", "e f g h."])
    out = assemble(blocks, plan, ["One two three four.", "Five six seven eight."])
    assert [b.text for b in out] == ["H", "One two three four.", "", "Five six seven eight."]


@pytest.mark.skipif(shutil.which("soffice") is None or shutil.which("pdftotext") is None, reason="LibreOffice missing")
def test_pdf_roundtrip_keeps_detection(tmp_path):
    run(tmp_path, FakeGenerator(3), candidates_per_call=8)
    r = verify_file(tmp_path / "out" / "in.watermarked.docx", KEY, HashingEncoder(32), roundtrips=("pdf",))
    assert r["checks"]["pdf_text"]["detected"]


def test_cli_rejects_missing_or_short_key(monkeypatch):
    from semwm.rewrite.cli import load_key

    monkeypatch.setenv("SEMWM_KEY", "short")
    with pytest.raises(SystemExit):
        load_key(None)
    monkeypatch.setenv("SEMWM_KEY", "long-enough-secret")
    assert load_key(None) == "long-enough-secret"


class StubRewriter:
    """Returns a recognisable rewrite of the requested fact plus random words."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.calls = []

    def sample(self, paragraph, fact, n, temperature):
        self.calls.append(fact)
        stem = fact.rstrip(".").lower()
        return [f"Restated {stem} " + " ".join(self.rng.choice(WORDS, 3)) + "." for _ in range(n)]


def test_grounded_generator_covers_every_fact_once(tmp_path):
    from semwm.common.config import SemStampConfig
    from semwm.core import generate_document
    from semwm.semstamp import LSHPartition

    plan = make_plan(PARAS)
    stub = StubRewriter(1)
    gen = GroundedGenerator(None, None, plan, rewriter=stub, min_similarity=0)
    enc = HashingEncoder(32)
    part = LSHPartition(32, SemStampConfig(secret_key=KEY))
    res = generate_document(gen, enc, part, plan.total, candidates_per_call=4, max_trials=40,
                            fallback_text=gen.fallback_text)
    assert len(res.sentences) == plan.total
    for j, facts in enumerate(plan.facts):
        block = res.sentences[plan.offset[j]:plan.offset[j] + len(facts)]
        covered = sorted(gen._fact_of[s][1] for s in block)
        assert covered == list(range(len(facts)))          # each fact exactly once, any order
    # Several facts were tried for at least one position (steering), not only the next one in order.
    assert len(set(stub.calls)) == plan.total


def test_grounded_generator_fallback_uses_uncovered_source_sentence():
    plan = make_plan(PARAS)
    gen = GroundedGenerator(None, None, plan, rewriter=StubRewriter(), min_similarity=0)
    first = gen.candidates([], 2)[0]
    j, f = gen._fact_of[first]
    text = gen.fallback_text(1, [first])
    assert text in plan.facts[0] and gen._fact_of[text][1] != f


def test_pool_collection_and_summary(tmp_path):
    from semwm.rewrite.pools import collect_document, load_pool, parse_schedule, summary

    md = tmp_path / "doc.md"
    md.write_text("# T\n\n" + PARAS[0] + "\n\n" + PARAS[1] + "\n")
    enc = HashingEncoder(32)
    out = tmp_path / "pools"
    out.mkdir()
    r = collect_document(md, out, StubRewriter(2), enc, enc, parse_schedule("0.7:3,1.1:2"), log=lambda m: None)
    assert r["facts"] == 7 and r["candidates"] == 35
    meta, cand, facts = load_pool(out, "doc")
    assert cand.shape == (35, 32) and facts.shape == (7, 32)
    assert {c["temperature"] for c in meta["candidates"]} == {0.7, 1.1}
    assert all("sim_fact" in c for c in meta["candidates"] if c["text"])
    rows = summary(out, keys=2, min_similarity=-1)
    assert rows[0]["facts"] == 7 and rows[0]["regions_per_fact@margin0.0"] >= 1
    with pytest.raises(ValueError):
        parse_schedule("0.7:0")


def test_verify_takes_bits_and_lambda_from_the_report(tmp_path):
    from semwm.rewrite.cli import detection_settings

    out = tmp_path / "doc.watermarked.docx"
    out.write_bytes(b"x")
    assert detection_settings(out, None, None) == (3, 0.25, "default")
    (tmp_path / "doc.watermarked.report.json").write_text(json.dumps({"config": {"n_bits": 4, "lmbd": 0.25}}))
    assert detection_settings(out, None, None) == (4, 0.25, "report")
    assert detection_settings(out, 3, None) == (3, 0.25, "command line")


def test_four_bit_watermark_round_trip(tmp_path):
    from semwm.common.config import SemStampConfig

    r = run(tmp_path, FakeGenerator(4), candidates_per_call=8, n_bits=4, margin=0.0)
    assert r["checks"]["as_saved"]["detected"] and r["config"]["n_bits"] == 4
    out = tmp_path / "out" / "in.watermarked.docx"
    assert verify_file(out, KEY, HashingEncoder(32), cfg=SemStampConfig(n_bits=4))["checks"]["as_saved"]["detected"]
