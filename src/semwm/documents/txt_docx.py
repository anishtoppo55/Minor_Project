"""TXT <-> DOCX."""

from __future__ import annotations

from pathlib import Path


def text_to_docx(text: str, path: str | Path, paragraph_sentences: int = 5) -> Path:
    """Write text to a DOCX, grouping sentences into paragraphs of `paragraph_sentences`."""
    from docx import Document

    from ..common.text import join_sentences, split_sentences

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sents = split_sentences(text)
    doc = Document()
    for i in range(0, len(sents), paragraph_sentences):
        doc.add_paragraph(join_sentences(sents[i:i + paragraph_sentences]))
    doc.save(str(path))
    return path


def docx_to_text(path: str | Path) -> str:
    from docx import Document

    return "\n".join(p.text for p in Document(str(path)).paragraphs if p.text.strip())
