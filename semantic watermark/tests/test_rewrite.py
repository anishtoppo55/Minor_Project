import json
import shutil

import numpy as np
import pytest

from semwm.encoders.sentence_encoder import HashingEncoder
from semwm.rewrite.chain import chain_from_text, chain_sentences, is_scorable
from semwm.rewrite.document_io import Block, read_document, write_docx
from semwm.rewrite.grounded import accept_text, make_plan, numbers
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


def test_accept_text_filters():
    src = "The plant produced 40 tonnes in 2021. Output rose."
    assert accept_text("The plant made 40 tonnes in 2021.", [], src)
    assert not accept_text("The plant made 45 tonnes in 2021.", [], src)       # invented number
    assert not accept_text("Two sentences here. And another one here.", [], src)
    assert not accept_text("Short one.", [], src)
    assert not accept_text("The plant made 40 tonnes.", ["The plant made 40 tonnes."], src)  # repeat
    assert numbers("1,200 units and 3.5 kg") == {"1200", "3.5"}


def test_plan_locate_and_targets():
    plan = make_plan(PARAS)
    assert plan.targets == [4, 3] and plan.total == 7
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
