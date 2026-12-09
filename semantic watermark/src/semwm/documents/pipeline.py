"""Named document transformations from the experiment plan.

  D0  original text (no change)
  D1  TXT -> DOCX -> text                          (python-docx)
  D2  TXT -> DOCX -> PDF -> text via pypdf         (LibreOffice, naive extraction)
  D3  TXT -> PDF -> text via pdftotext             (reportlab single column)
  D4  TXT -> DOCX -> PDF -> OCR @150 dpi           (real OCR engine)
  D5  TXT -> DOCX -> PDF -> text via pdftotext     (LibreOffice)
  D6  TXT -> DOCX -> PDF -> 96 dpi image -> OCR    (screenshot-like)
  D7  copy and paste through an editor             (whitespace and quote normalisation)
  D8  TXT -> two-column PDF -> text via pdftotext -raw   (reading-order stress test)

Recovered text has no known sentence boundaries, so only automatic
segmentation applies to these transformations.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..common.text import normalize_text
from .docx_pdf import docx_to_pdf, libreoffice_available, text_to_pdf
from .pdf_extract import dehyphenate_and_join, pdf_to_text
from .pdf_ocr import available_engine, pdf_ocr
from .txt_docx import docx_to_text, text_to_docx


@dataclass
class Transformed:
    transform_id: str
    name: str
    text: str
    tools: str


def _docx_pdf(text: str, work: Path) -> tuple[Path, str]:
    """DOCX -> PDF once per work directory; D2/D4/D5/D6 reuse the same PDF."""
    tool_file = work / "doc.pdf.tool"
    if (work / "doc.pdf").exists() and tool_file.exists():
        return work / "doc.pdf", tool_file.read_text()
    docx = text_to_docx(text, work / "doc.docx")
    if libreoffice_available():
        pdf, tool = docx_to_pdf(docx, work), "libreoffice"
    else:
        pdf, tool = text_to_pdf(docx_to_text(docx), work / "doc.pdf"), "reportlab(fallback)"
    tool_file.write_text(tool)
    return pdf, tool


def _d0(text, work): return Transformed("D0", "original", text, "-")
def _d1(text, work): return Transformed("D1", "txt_to_docx", docx_to_text(text_to_docx(text, work / "d.docx")), "python-docx")
def _d7(text, work): return Transformed("D7", "copy_paste_editor", normalize_text(text.replace("\n", " ")), "normalize")


def _d2(text, work):
    pdf, tool = _docx_pdf(text, work)
    return Transformed("D2", "docx_to_pdf", dehyphenate_and_join(pdf_to_text(pdf, "pypdf")), f"{tool}+pypdf")


def _d3(text, work):
    pdf = text_to_pdf(text, work / "plain.pdf")
    return Transformed("D3", "pdf_to_txt", dehyphenate_and_join(pdf_to_text(pdf)), "reportlab+pdftotext")


def _d4(text, work):
    pdf, tool = _docx_pdf(text, work)
    return Transformed("D4", "pdf_ocr", dehyphenate_and_join(pdf_ocr(pdf, dpi=150)), f"{tool}+{available_engine()}@150dpi")


def _d5(text, work):
    pdf, tool = _docx_pdf(text, work)
    return Transformed("D5", "docx_pdf_txt", dehyphenate_and_join(pdf_to_text(pdf)), f"{tool}+pdftotext")


def _d6(text, work):
    pdf, tool = _docx_pdf(text, work)
    return Transformed("D6", "screenshot_ocr", dehyphenate_and_join(pdf_ocr(pdf, dpi=96)), f"{tool}+{available_engine()}@96dpi")


def _d8(text, work):
    pdf = text_to_pdf(text, work / "twocol.pdf", columns=2)
    return Transformed("D8", "two_column_raw", dehyphenate_and_join(pdf_to_text(pdf, "pdftotext-raw")), "reportlab+pdftotext-raw")


TRANSFORMS = {"D0": _d0, "D1": _d1, "D2": _d2, "D3": _d3, "D4": _d4, "D5": _d5, "D6": _d6, "D7": _d7, "D8": _d8}
OCR_TRANSFORMS = {"D4", "D6"}


def run_transform(transform_id: str, text: str, work_dir: str | Path | None = None) -> Transformed:
    if transform_id not in TRANSFORMS:
        raise KeyError(f"unknown transform {transform_id!r}; choose from {sorted(TRANSFORMS)}")
    if work_dir is not None:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
        return TRANSFORMS[transform_id](text, Path(work_dir))
    with tempfile.TemporaryDirectory() as tmp:
        return TRANSFORMS[transform_id](text, Path(tmp))
