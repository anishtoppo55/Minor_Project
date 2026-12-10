"""Read documents into blocks and write rewritten blocks back out.

A block is one paragraph-level unit:
    prose    paragraph containing at least one scorable sentence (rewritten and watermarked)
    heading  title or heading (kept verbatim, not in the chain)
    other    anything else: empty lines, fragments, code (kept verbatim)

DOCX input is rewritten in place: only prose paragraph text changes, so styles,
tables, images, headers and footers stay as they were. PDF, TXT and Markdown
input lose their layout and are written as a new, plain DOCX.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .chain import scorable_sentences

SUPPORTED = (".docx", ".pdf", ".txt", ".md")


@dataclass
class Block:
    kind: str                      # "prose", "heading" or "other"
    text: str
    index: int | None = None       # paragraph index in the source DOCX
    style: str = ""


@dataclass
class SourceDocument:
    path: Path
    fmt: str
    blocks: list[Block] = field(default_factory=list)


def _classify(text: str, style: str = "") -> str:
    style_l = style.lower()
    if style_l.startswith(("heading", "title", "subtitle")):
        return "heading"
    if not text.strip():
        return "other"
    if scorable_sentences(text):
        return "prose"
    words = text.split()
    if len(words) <= 12 and not text.rstrip().endswith((".", "!", "?", ":", ";", ",")):
        return "heading"
    return "other"


def _paragraphs_from_lines(text: str) -> list[str]:
    """Blank-line separated paragraphs; wrapped lines joined, hyphenated breaks repaired."""
    text = text.replace("\r\n", "\n").replace("\f", "\n\n")
    paras = []
    for chunk in re.split(r"\n\s*\n", text):
        chunk = re.sub(r"(\w)-\n(\w)", r"\1\2", chunk.strip())
        lines = [l.strip() for l in chunk.split("\n") if l.strip()]
        if not lines:
            continue
        # A short first line without end punctuation followed by more text is a heading.
        if len(lines) > 1 and _classify(lines[0]) == "heading" and not scorable_sentences(lines[0]):
            paras.append(lines[0])
            lines = lines[1:]
        paras.append(" ".join(lines))
    return paras


def read_docx(path: Path) -> SourceDocument:
    from docx import Document

    doc = Document(str(path))
    blocks = []
    for i, p in enumerate(doc.paragraphs):
        style = p.style.name if p.style is not None else ""
        blocks.append(Block(_classify(p.text, style), p.text, index=i, style=style))
    return SourceDocument(path, "docx", blocks)


def read_pdf(path: Path) -> SourceDocument:
    from ..documents.pdf_extract import pdf_to_text

    return SourceDocument(path, "pdf", [Block(_classify(t), t) for t in _paragraphs_from_lines(pdf_to_text(path))])


def read_txt(path: Path) -> SourceDocument:
    text = path.read_text(encoding="utf-8", errors="replace")
    return SourceDocument(path, "txt", [Block(_classify(t), t) for t in _paragraphs_from_lines(text)])


_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")


_MD_CODE = re.compile(r"`([^`]*)`")
_MD_STRONG = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_MD_EM = re.compile(r"(?<![\w*])([*_])(?=\S)(.+?)(?<=\S)\1(?![\w*])")


def _md_inline(text: str) -> str:
    """Remove link syntax, inline-code backticks and paired emphasis; keep `a/*.csv` or `green_fraction`."""
    text = _MD_LINK.sub(r"\1", text)
    codes: list[str] = []

    def stash(m):
        codes.append(m.group(1))
        return f"\x00{len(codes) - 1}\x00"

    text = _MD_CODE.sub(stash, text)
    text = _MD_STRONG.sub(r"\2", text)
    text = _MD_EM.sub(r"\2", text)
    text = re.sub("\x00(\\d+)\x00", lambda m: codes[int(m.group(1))], text)
    return text.strip()


def read_md(path: Path) -> SourceDocument:
    """Markdown: '#' lines are headings, list items and paragraphs become blocks, code is kept as 'other'."""
    blocks: list[Block] = []
    para: list[str] = []
    in_code = False

    def flush():
        if para:
            t = _md_inline(" ".join(para))
            blocks.append(Block(_classify(t), t))
            para.clear()

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("```"):
            flush()
            in_code = not in_code
            continue
        if in_code:
            blocks.append(Block("other", line))
            continue
        if not s:
            flush()
        elif s.startswith("#"):
            flush()
            blocks.append(Block("heading", _md_inline(s.lstrip("#"))))
        elif re.match(r"^([-*+]|\d+[.)])\s+", s):
            flush()
            t = _md_inline(re.sub(r"^([-*+]|\d+[.)])\s+", "", s))
            blocks.append(Block(_classify(t), t))
        elif s.startswith("|") or s.startswith(">"):
            flush()
            blocks.append(Block("other", s))
        else:
            para.append(s)
    flush()
    return SourceDocument(path, "md", blocks)


def read_document(path: str | Path) -> SourceDocument:
    path = Path(path)
    suffix = path.suffix.lower()
    readers = {".docx": read_docx, ".pdf": read_pdf, ".txt": read_txt, ".md": read_md}
    if suffix not in readers:
        raise ValueError(f"unsupported format {suffix!r}; use one of {SUPPORTED}")
    return readers[suffix](path)


def _set_paragraph_text(paragraph, text: str) -> None:
    """Replace text but keep the first run's formatting and the paragraph style."""
    runs = paragraph.runs
    if not runs:
        paragraph.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r.text = ""


def write_docx(source: SourceDocument, blocks: list[Block], out_path: str | Path) -> Path:
    """Write rewritten blocks. DOCX sources are edited in place; others become a new DOCX."""
    from docx import Document

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if source.fmt == "docx":
        shutil.copyfile(source.path, out_path)
        doc = Document(str(out_path))
        paragraphs = doc.paragraphs
        for b in blocks:
            if b.kind == "prose" and b.index is not None and paragraphs[b.index].text != b.text:
                _set_paragraph_text(paragraphs[b.index], b.text)
        doc.save(str(out_path))
        return out_path
    doc = Document()
    for b in blocks:
        if not b.text.strip():
            continue
        if b.kind == "heading":
            doc.add_heading(b.text, level=1)
        else:
            doc.add_paragraph(b.text)
    doc.save(str(out_path))
    return out_path


def write_txt(blocks: list[Block], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n".join(b.text for b in blocks if b.text.strip()) + "\n", encoding="utf-8")
    return out_path


def write_pdf(docx_path: str | Path, out_dir: str | Path) -> tuple[Path, str]:
    """DOCX -> PDF with LibreOffice when installed, otherwise a plain reportlab rendering."""
    from ..documents.docx_pdf import docx_to_pdf, libreoffice_available, text_to_pdf
    from ..documents.txt_docx import docx_to_text

    out_dir = Path(out_dir)
    if libreoffice_available():
        return docx_to_pdf(docx_path, out_dir), "libreoffice"
    target = out_dir / (Path(docx_path).stem + ".pdf")
    return text_to_pdf(docx_to_text(docx_path), target), "reportlab"
