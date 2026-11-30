"""Build real DOCX, PDF, and raster OCR fixtures from the saved V0 baseline."""

import argparse
import csv
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from docx import Document
from pypdf import PdfReader
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent
FONT = "FixtureBody"
FONT_SIZE = 11
LINE_STEP = 14
MARGIN = 54
PAGE_WIDTH, PAGE_HEIGHT = letter
GUTTER = 32


@dataclass(frozen=True)
class PositionedLine:
    text: str
    x: float
    top: float


def baseline_rows(limit: int | None):
    # Normalize checkout CRLF inside CSV fields to the original LF characters.
    with (ROOT / "experiments/baseline_results.csv").open(encoding="utf-8") as handle:
        seen = {"normal": 0, "watermarked": 0}
        for row in csv.DictReader(handle):
            condition = row["condition"]
            if limit is None or seen[condition] < limit:
                seen[condition] += 1
                yield row


def docx_extract(text: str, qa_dir: Path | None) -> str:
    doc = Document()
    for paragraph in text.split("\n\n"):
        doc.add_paragraph(paragraph)
    stream = BytesIO()
    doc.save(stream)
    if qa_dir is not None:
        (qa_dir / "fixture.docx").write_bytes(stream.getvalue())
    stream.seek(0)
    return "\n\n".join(paragraph.text for paragraph in Document(stream).paragraphs)


def wrapped_lines(text: str, width: float) -> list[tuple[str, int]]:
    lines = []
    gap = 0
    for source_line in text.splitlines():
        words = source_line.split()
        if not words:
            gap = 12
            continue
        carry = words[0]
        for word in words[1:]:
            joined = f"{carry} {word}"
            if pdfmetrics.stringWidth(joined, FONT, FONT_SIZE) <= width:
                carry = joined
            else:
                lines.append((carry, gap))
                carry, gap = word, 0
        lines.append((carry, gap))
        gap = 6
    return lines


def write_pdf(path: Path, text: str, columns: int) -> None:
    width = (PAGE_WIDTH - 2 * MARGIN - (columns - 1) * GUTTER) / columns
    lines = wrapped_lines(text, width)
    # Accommodate hard breaks as well as wrapped lines within the page body.
    max_lines = 23 * columns
    pdf = canvas.Canvas(str(path), pagesize=letter, invariant=1)
    for first in range(0, max(1, len(lines)), max_lines):
        page_lines = lines[first:first + max_lines]
        split = (len(page_lines) + columns - 1) // columns
        draws = []
        for column in range(columns):
            y = PAGE_HEIGHT - 72
            for index, (line, gap) in enumerate(page_lines[column * split:(column + 1) * split]):
                if index:
                    y -= LINE_STEP + gap
                draws.append((y, MARGIN + column * (width + GUTTER), line))
        pdf.setFont(FONT, 9)
        pdf.drawString(MARGIN, PAGE_HEIGHT - 28, "Document copy")
        pdf.drawRightString(PAGE_WIDTH - MARGIN, 26, f"Page {first // max_lines + 1}")
        for y, x, line in sorted(draws, key=lambda item: (-item[0], item[1])):
            line_width = pdfmetrics.stringWidth(line, FONT, FONT_SIZE)
            pdf.setFont(FONT, FONT_SIZE * min(1, width / line_width))
            pdf.drawString(x, y, line)
        pdf.showPage()
    pdf.save()


def restore_layout(lines: list[PositionedLine], width: float, height: float) -> str:
    """Reorder left-aligned columns and use vertical gaps to recover hard breaks."""
    body = [line for line in lines if height * 0.065 < line.top < height * 0.94]
    columns = ([line for line in body if line.x < width * 0.5],
               [line for line in body if line.x >= width * 0.5])
    ordered = columns if all(len(column) >= 2 for column in columns) else (body,)
    paragraphs = []
    for column in ordered:
        rows = sorted(column, key=lambda line: (line.top, line.x))
        if not rows:
            continue
        gaps = [b.top - a.top for a, b in zip(rows, rows[1:]) if b.top > a.top]
        typical_gap = median(sorted(gaps)[:max(1, len(gaps) // 2)]) if gaps else height / 56
        parts = [rows[0].text]
        for before, after in zip(rows, rows[1:]):
            gap = after.top - before.top
            sep = "\n\n" if gap > 1.65 * typical_gap else "\n" if gap > 1.25 * typical_gap else " "
            parts.extend((sep, after.text))
        paragraphs.append("".join(parts))
    return " ".join(paragraphs)


def pdf_extract(path: Path) -> dict:
    raw, layout = [], []
    for page in PdfReader(path).pages:
        lines = []

        def visit(text, user_matrix, text_matrix, font, size):
            text = text.strip()
            if text:
                lines.append(PositionedLine(text, text_matrix[4], float(page.mediabox.height) - text_matrix[5]))

        raw.append(page.extract_text(visitor_text=visit))
        layout.append(restore_layout(lines, float(page.mediabox.width), float(page.mediabox.height)))
    return {"raw": "\n".join(raw), "layout": " ".join(layout)}


def ocr_extract(pages: list[dict]) -> dict:
    raw, layout = [], []
    for page in pages:
        width = page["width"]
        lines = []
        for line in page["lines"]:
            raw.append(line["text"])
            words = sorted(line["words"], key=lambda word: word["x"])
            columns = [[]]
            for word in words:
                if columns[-1]:
                    previous = columns[-1][-1]
                    gap = word["x"] - (previous["x"] + previous["width"])
                    if previous["x"] < width / 2 <= word["x"] and gap > width * 0.035:
                        columns.append([])
                columns[-1].append(word)
            for group in columns:
                if group:
                    lines.append(PositionedLine(" ".join(word["text"] for word in group), group[0]["x"],
                                                median(word["y"] for word in group)))
        layout.append(restore_layout(lines, width, page["height"]))
    return {"raw": "\n".join(raw), "layout": " ".join(layout)}


def recognize_pages(paths: list[str], temp: Path) -> dict:
    manifest, extracted = temp / "ocr_manifest.json", temp / "ocr_lines.jsonl"
    manifest.write_text(json.dumps(paths), encoding="utf-8")
    subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "RemoteSigned",
                    "-File", str(ROOT / "experiments/recognize_pages.ps1"),
                    "-Manifest", str(manifest), "-Output", str(extracted)], check=True)
    pages_by_path = {}
    for line in extracted.read_text(encoding="utf-8").splitlines():
        page = json.loads(line)
        pages_by_path[page["path"]] = page
    return pages_by_path


def prepare(args, temp: Path) -> list[dict]:
    records = []
    image_paths = []
    for row in baseline_rows(args.per_condition):
        text = row["generated_text"]
        name = row["sample_id"]
        qa_dir = args.qa_dir if not records else None
        docx = docx_extract(text, qa_dir)
        single = temp / f"{name}-single.pdf"
        columns = temp / f"{name}-columns.pdf"
        write_pdf(single, text, columns=1)
        write_pdf(columns, text, columns=2)
        prefix = temp / f"{name}-scan"
        subprocess.run([args.pdftoppm, "-r", str(args.dpi), "-png", str(columns), str(prefix)], check=True)
        pages = sorted(temp.glob(f"{prefix.name}-*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
        if not pages:
            raise RuntimeError(f"Poppler produced no images for sample {name}")
        if qa_dir is not None:
            shutil.copy2(columns, qa_dir / "fixture-columns.pdf")
            shutil.copy2(single, qa_dir / "fixture-single.pdf")
            for i, page in enumerate(pages, 1):
                shutil.copy2(page, qa_dir / f"fixture-page-{i}.png")
        image_paths.append([str(page) for page in pages])
        records.append({
            "sample_id": int(name), "condition": row["condition"], "prompt_id": int(row["prompt_id"]),
            "original_green_tokens": int(row["green_tokens"]), "original_tokens_evaluated": int(row["tokens_evaluated"]),
            "extracts": {"original": {"raw": text}, "docx": {"raw": docx},
                         "pdf_single": pdf_extract(single), "pdf_columns": pdf_extract(columns)},
        })

    pages_by_path = recognize_pages([p for paths in image_paths for p in paths], temp)
    for record, paths in zip(records, image_paths):
        record["extracts"]["ocr_columns"] = ocr_extract([pages_by_path[path] for path in paths])
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True, help="a TrueType font with English text coverage")
    parser.add_argument("--per-condition", type=int, help="limit each V0 class for a smoke test")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--pdftoppm", default="pdftoppm")
    parser.add_argument("--qa-dir", type=Path, help="save one fixture of each type for visual inspection")
    args = parser.parse_args()
    if args.dpi < 72 or (args.per_condition is not None and args.per_condition < 1):
        parser.error("DPI must be at least 72 and the sample limit must be positive")
    if args.qa_dir is not None:
        args.qa_dir.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont(FONT, str(args.font)))
    with TemporaryDirectory(prefix="watermark-roundtrip-") as temp:
        records = prepare(args, Path(temp))
    args.output.write_text(json.dumps({"dpi": args.dpi, "font": args.font.name, "records": records}, ensure_ascii=False),
                           encoding="utf-8")
    print(f"Prepared {len(records)} source documents across DOCX, PDF, and OCR", flush=True)


if __name__ == "__main__":
    main()
