"""Export a generated watermark example and read Word body text for inspection."""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml.etree import XMLSyntaxError


def export_docx(title: str, text: str) -> bytes:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)

    for name, size in (("Normal", 12), ("Title", 18)):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.line_spacing = 1.1
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.widow_control = True
        fonts = style.element.rPr.rFonts
        for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{attribute}"), None)
        for attribute in ("eastAsia", "cs"):
            fonts.set(qn(f"w:{attribute}"), "Times New Roman")
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    doc.styles["Title"].paragraph_format.keep_with_next = True
    doc.core_properties.title = title
    doc.core_properties.author = "Watermark Inspector"

    doc.add_paragraph(title, style="Title")
    for paragraph in re.split(r"\n[ \t]*\n+", text.strip()):
        if paragraph.strip():
            doc.add_paragraph(paragraph.strip())
    output = BytesIO()
    doc.save(output)
    return output.getvalue()


def read_sections(path: Path) -> list[str]:
    """Group body paragraphs at Heading 1 boundaries instead of guessing print pages."""
    try:
        doc = Document(path)
    except (BadZipFile, PackageNotFoundError, KeyError, ValueError, XMLSyntaxError) as error:
        raise ValueError("This DOCX could not be read.") from error
    sections = []
    paragraphs = []
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        if paragraph.style.style_id == "Heading1" and paragraphs:
            sections.append("\n\n".join(paragraphs))
            paragraphs = []
        paragraphs.append(text)
    if paragraphs:
        sections.append("\n\n".join(paragraphs))
    return sections


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="Generation JSON containing title and text")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = json.loads(args.sample.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(export_docx(source["title"], source["text"]))


if __name__ == "__main__":
    main()
