import shutil

import pytest

from semwm.common.text import split_sentences
from semwm.documents import run_transform
from semwm.documents.docx_pdf import libreoffice_available, text_to_pdf
from semwm.documents.pdf_extract import dehyphenate_and_join, pdf_to_text
from semwm.documents.txt_docx import docx_to_text, text_to_docx

TEXT = ("Solar panels convert sunlight into electricity. The cells are made of silicon and produce direct current. "
        "An inverter then converts it to alternating current for homes. Efficiency depends on temperature and angle. "
        "Modern panels last for decades with little maintenance.")


def words(t):
    return " ".join(t.split())


def test_docx_roundtrip_preserves_text(tmp_path):
    out = docx_to_text(text_to_docx(TEXT, tmp_path / "a.docx"))
    assert words(out) == TEXT


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="poppler not installed")
def test_pdf_extraction_roundtrip(tmp_path):
    pdf = text_to_pdf(TEXT, tmp_path / "a.pdf")
    assert words(dehyphenate_and_join(pdf_to_text(pdf))) == TEXT
    assert words(dehyphenate_and_join(pdf_to_text(pdf, "pypdf"))) == TEXT


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="poppler not installed")
def test_two_column_pdf_keeps_sentences(tmp_path):
    long_text = " ".join([TEXT] * 6)
    out = run_transform("D8", long_text, tmp_path)
    assert len(split_sentences(out.text)) >= len(split_sentences(long_text)) - 2


def test_editor_roundtrip_normalizes_whitespace():
    assert run_transform("D7", "A  b\nc \u201cd\u201d").text == 'A b c "d"'


@pytest.mark.skipif(not libreoffice_available() or shutil.which("pdftotext") is None, reason="LibreOffice missing")
def test_libreoffice_chain_preserves_words(tmp_path):
    out = run_transform("D5", TEXT, tmp_path)
    assert words(out.text) == TEXT and "libreoffice" in out.tools


def test_unknown_transform():
    with pytest.raises(KeyError):
        run_transform("D99", "x")
