"""Build the pilot input set: excerpts of about 30 sentences from the project's own docs.

    python scripts/make_pilot_docs.py              pilot set (5 documents)  -> examples/pilot/
    python scripts/make_pilot_docs.py --set sweep  sweep set (10 documents) -> examples/sweep/

Each set mixes Markdown, DOCX and PDF so every reader is used. The sweep set is the pilot set
plus five excerpts from later sections of the same documents (no overlapping sentences).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SEM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SEM_ROOT / "src"))
os.environ.setdefault("NLTK_DATA", str(SEM_ROOT / "models" / "nltk_data"))
SOURCE_DIR = SEM_ROOT / "docs" / "source_texts"   # the project documents the excerpts come from

from semwm.rewrite.chain import scorable_sentences  # noqa: E402
from semwm.rewrite.document_io import read_md  # noqa: E402

SOURCES = {"how_it_works": "HOW_IT_WORKS.md", "literature_review": "LITERATURE_REVIEW.md",
           "document_roundtrip": "DOCUMENT_ROUNDTRIP.md", "semstamp_reproduction": "SEMSTAMP_REPRODUCTION.md",
           "semantic_plan_review": "SEMANTIC_PLAN_REVIEW.md"}
# Later sections for the sweep set: (name, source, sentences to skip, format)
EXTRA = [("how_it_works_part2", "HOW_IT_WORKS.md", 40, "md"), ("how_it_works_part3", "HOW_IT_WORKS.md", 85, "docx"),
         ("literature_review_part2", "LITERATURE_REVIEW.md", 45, "md"),
         ("document_roundtrip_part2", "DOCUMENT_ROUNDTRIP.md", 40, "pdf"), ("readme_overview", "PROJECT_README.md", 0, "md")]
FORMATS = {"literature_review": "docx", "document_roundtrip": "pdf"}
TARGET = 30


def excerpt(path: Path, target: int = TARGET, skip: int = 0) -> list[tuple[str, str]]:
    """(kind, text) blocks until about `target` scorable sentences, after skipping `skip` sentences."""
    out, count, seen = [], 0, 0
    for b in read_md(path).blocks:
        if seen < skip:
            seen += len(scorable_sentences(b.text)) if b.kind == "prose" else 0
            continue
        if b.kind == "heading":
            out.append(("heading", b.text))
        elif b.kind == "prose":
            out.append(("prose", b.text))
            count += len(scorable_sentences(b.text))
            if count >= target:
                break
    while out and out[-1][0] == "heading":
        out.pop()
    return out


def to_md(blocks, path: Path) -> None:
    path.write_text("\n\n".join(("# " + t) if k == "heading" else t for k, t in blocks) + "\n", encoding="utf-8")


def to_docx(blocks, path: Path) -> None:
    from docx import Document

    doc = Document()
    for k, t in blocks:
        doc.add_heading(t, level=1) if k == "heading" else doc.add_paragraph(t)
    doc.save(str(path))


def write(name: str, blocks, fmt: str, out: Path) -> int:
    if fmt == "docx":
        to_docx(blocks, out / f"{name}.docx")
    elif fmt == "pdf":
        from semwm.documents.docx_pdf import docx_to_pdf

        to_docx(blocks, out / f"{name}.docx")
        docx_to_pdf(out / f"{name}.docx", out)
        (out / f"{name}.docx").unlink()
    else:
        to_md(blocks, out / f"{name}.md")
    return sum(len(scorable_sentences(t)) for k, t in blocks if k == "prose")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["pilot", "sweep"], default="pilot")
    which = ap.parse_args().set
    out = SEM_ROOT / "examples" / which
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(name, src, 0, FORMATS.get(name, "md")) for name, src in SOURCES.items()]
    if which == "sweep":
        jobs += EXTRA
    for name, src, skip, fmt in jobs:
        print(f"{name}: {write(name, excerpt(SOURCE_DIR / src, skip=skip), fmt, out)} sentences ({fmt})")


if __name__ == "__main__":
    main()
