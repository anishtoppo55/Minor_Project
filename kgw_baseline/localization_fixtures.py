"""Create matched PDF fixtures for the localization demo and benchmark."""

import csv
from io import BytesIO
from pathlib import Path
import random
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from localize_pdf import pdf_text

ROOT = Path(__file__).resolve().parent
PAPER_WIDTH, PAPER_HEIGHT = letter
LEFT, RIGHT, BOTTOM = 62, 550, 72
FONT, SIZE, LEADING = "Helvetica", 11, 15
EDITS = ("unchanged", "reword", "reorder", "shorten")
PHRASES = {
    "in addition": "also", "for example": "for instance", "as a result": "consequently",
    "typically": "usually", "important": "significant", "approximately": "roughly",
    "a large number of": "many", "in order to": "to", "various": "several",
    "begin": "start", "basic": "fundamental", "in general": "generally",
    "allows": "enables", "requires": "needs", "demonstrates": "shows",
    "on a regular basis": "regularly", "generally": "usually", "occasionally": "sometimes",
    "typically includes": "usually includes", "according to": "based on",
}
EDIT_PATTERN = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(PHRASES, key=len, reverse=True))) + r")\b", re.I)


def development_rows() -> list[dict]:
    with (ROOT / "experiments/baseline_results.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def apply_edit(text: str, family: str, seed: int) -> tuple[str, list[dict]]:
    source = " ".join(text.split())
    rng = random.Random(seed)
    if family == "unchanged":
        return source, []
    if family == "reword":
        matches = list(EDIT_PATTERN.finditer(source))
        chosen = rng.sample(matches, k=min(len(matches), 5))
        changes = []
        for hit in sorted(chosen, key=lambda x: x.start(), reverse=True):
            old = hit.group()
            new = PHRASES[old.lower()]
            if old[0].isupper():
                new = new[0].upper() + new[1:]
            source = source[:hit.start()] + new + source[hit.end():]
            changes.append({"offset": hit.start(), "before": old, "after": new})
        return source, changes
    if family not in ("reorder", "shorten"):
        raise ValueError(f"Unknown edit family {family}")
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9“"])', source)
    if len(sentences) < 4:
        return source, []
    interior = list(range(1, len(sentences) - 1))
    if family == "reorder":
        i, j = sorted(rng.sample(interior, 2))
        sentences[i], sentences[j] = sentences[j], sentences[i]
        return " ".join(sentences), [{"swapped_indices": [i, j]}]
    removable = [i for i in interior if len(sentences[i].split()) <= len(source.split()) * 0.30]
    if not removable:
        return source, []
    index = rng.choice(removable)
    removed = sentences.pop(index)
    return " ".join(sentences), [{"removed_index": index, "removed_text": removed}]


def wrap_body(text: str):
    carry = ""
    for word in text.split():
        joined = f"{carry} {word}".strip()
        if carry and stringWidth(joined, FONT, SIZE) > RIGHT - LEFT:
            yield carry
            carry = word
        else:
            carry = joined
    if carry:
        yield carry


def document_pdf(pages: list[list[str]], title: str) -> bytes:
    stream = BytesIO()
    pdf = Canvas(stream, pagesize=letter, invariant=1)
    pdf.setTitle(title)
    for index, blocks in enumerate(pages, 1):
        pdf.setFillColor(colors.HexColor("#273d53"))
        pdf.setFont("Helvetica-Bold", 19)
        pdf.drawString(LEFT, PAPER_HEIGHT - 58, title)
        pdf.setStrokeColor(colors.HexColor("#ced9e2"))
        pdf.line(LEFT, PAPER_HEIGHT - 70, RIGHT, PAPER_HEIGHT - 70)
        pdf.setFillColor(colors.HexColor("#27313a"))
        pdf.setFont(FONT, SIZE)
        y = PAPER_HEIGHT - 106
        for text in blocks:
            for line in wrap_body(pdf_text(text)):
                if y < BOTTOM:
                    raise ValueError(f"Page {index} overflows. Reduce the supplied text.")
                pdf.drawString(LEFT, y, line)
                y -= LEADING
            y -= 13
        pdf.setFont(FONT, 9)
        pdf.setFillColor(colors.HexColor("#566878"))
        pdf.drawRightString(RIGHT, 45, f"Page {index} / {len(pages)}")
        pdf.showPage()
    pdf.save()
    return stream.getvalue()


def demo_pdf(marked: bool) -> bytes:
    rows = development_rows()
    normals = [r["generated_text"] for r in rows if r["condition"] == "normal"]
    positives = [r for r in rows if r["condition"] == "watermarked"
                 and int(r["tokens_evaluated"]) >= 115]
    selected = max(positives, key=lambda row: float(row["z_score"]))["generated_text"]
    pages = [[normals[i]] for i in range(30)]
    pages[16] = [
        "This section describes a reference example used during the evaluation.",
        selected if marked else normals[30],
        "The remaining pages contain additional observations and supporting examples.",
    ]
    return document_pdf(pages, "Field notes and reference examples")


def benchmark_pages(background: list[str], target: str, slot: int) -> list[list[str]]:
    pages = [[text] for text in background]
    left, *rest = re.split(r"(?<=[.!?])\s+", " ".join(background[slot].split()), maxsplit=1)
    pages[slot] = [left, target, *rest]
    return pages


def rasterize_pdf(path: Path, output: Path, dpi: int = 150) -> None:
    with TemporaryDirectory(prefix="watermark-raster-") as directory:
        prefix = Path(directory) / "page"
        subprocess.run(
            ["pdftoppm", "-r", str(dpi), "-png", str(path), str(prefix)],
            check=True, capture_output=True, timeout=90,
        )
        images = sorted(prefix.parent.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
        if not images:
            raise ValueError("Poppler did not render any pages.")
        pdf = Canvas(str(output), pagesize=letter, invariant=1)
        for image in images:
            pdf.drawImage(ImageReader(str(image)), 0, 0, width=PAPER_WIDTH, height=PAPER_HEIGHT)
            pdf.showPage()
        pdf.save()
