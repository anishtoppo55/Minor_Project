"""Build the pilot input set: excerpts of about 30 sentences from the project's own docs.

    python scripts/make_pilot_docs.py        (run from "semantic watermark", PYTHONPATH=src)

Writes examples/pilot/: three Markdown files, one DOCX and one PDF, so every reader is used.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SEM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SEM_ROOT / "src"))
os.environ.setdefault("NLTK_DATA", str(SEM_ROOT.parent / "models" / "nltk_data"))

from semwm.rewrite.chain import scorable_sentences  # noqa: E402
from semwm.rewrite.document_io import read_md  # noqa: E402

SOURCES = {"how_it_works": "HOW_IT_WORKS.md", "literature_review": "LITERATURE_REVIEW.md",
           "document_roundtrip": "DOCUMENT_ROUNDTRIP.md", "semstamp_reproduction": "SEMSTAMP_REPRODUCTION.md",
           "semantic_plan_review": "SEMANTIC_PLAN_REVIEW.md"}
TARGET = 30
OUT = SEM_ROOT / "examples" / "pilot"


def excerpt(path: Path, target: int = TARGET) -> list[tuple[str, str]]:
    """(kind, text) blocks until about `target` scorable sentences; links and markup already stripped."""
    out, count = [], 0
    for b in read_md(path).blocks:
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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = list(SOURCES)
    for name in names:
        blocks = excerpt(SEM_ROOT.parent / SOURCES[name])
        n = sum(len(scorable_sentences(t)) for k, t in blocks if k == "prose")
        if name == "literature_review":
            to_docx(blocks, OUT / f"{name}.docx")
        elif name == "document_roundtrip":
            from semwm.documents.docx_pdf import docx_to_pdf

            to_docx(blocks, OUT / f"{name}.docx")
            docx_to_pdf(OUT / f"{name}.docx", OUT)
            (OUT / f"{name}.docx").unlink()
        else:
            to_md(blocks, OUT / f"{name}.md")
        print(f"{name}: {n} sentences")


if __name__ == "__main__":
    main()
