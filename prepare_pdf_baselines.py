"""Add two upstream PDF parsers as fixed views on the same two-column fixtures."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import opendataloader_pdf
import pymupdf
import pymupdf4llm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from prepare_roundtrip import FONT, write_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixtures = json.loads(args.fixtures.read_text(encoding="utf-8"))
    if args.font.name != fixtures["font"]:
        parser.error("use the same font as the initial fixture run")
    pdfmetrics.registerFont(TTFont(FONT, str(args.font)))
    with TemporaryDirectory(prefix="watermark-upstream-pdf-") as temp:
        directory = Path(temp)
        input_dir = directory / "pdf"
        input_dir.mkdir()
        pdfs = []
        for row in fixtures["records"]:
            path = input_dir / f"{row['sample_id']}.pdf"
            write_pdf(path, row["extracts"]["original"]["raw"], columns=2)
            pdfs.append(path)
        plain = directory / "opendataloader"
        plain.mkdir()
        opendataloader_pdf.convert(input_path=str(input_dir), output_dir=str(plain),
                                   format="text", image_output="off", quiet=True)
        for row, path in zip(fixtures["records"], pdfs):
            original = row["extracts"]["original"]
            columns = row["extracts"]["pdf_columns"]
            columns["opendataloader"] = (plain / f"{path.stem}.txt").read_text(encoding="utf-8").strip()
            with pymupdf.open(path) as document:
                columns["pymupdf4llm"] = pymupdf4llm.to_markdown(
                    document, margins=(0, 50, 0, 47), ignore_graphics=True, ignore_images=True,
                ).strip()
            row["extracts"] = {"original": original, "pdf_columns": columns}
    fixtures["upstream_parsers"] = {name: version(name) for name in ("opendataloader-pdf", "pymupdf", "pymupdf4llm")}
    args.output.write_text(json.dumps(fixtures, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared upstream PDF parser views for {len(fixtures['records'])} source documents", flush=True)


if __name__ == "__main__":
    main()
