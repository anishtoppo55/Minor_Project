"""Build a reproducible edited document for the interactive demo."""

import random

from localization_fixtures import apply_edit, benchmark_pages, development_rows, document_pdf


EDIT_ORDER = ("reorder", "reword", "shorten")
MAX_SOURCE_CHARS = 6000


def edit_passage(text: str, edits: list[str], seed: int) -> dict:
    original = " ".join(text.split())
    edited = original
    operations = []
    for index, name in enumerate(EDIT_ORDER):
        if name in edits:
            edited, changes = apply_edit(edited, name, seed + index)
            operations.append({"kind": name, "changes": changes})
    return {
        "original": original, "edited": edited, "operations": operations,
        "before_words": len(original.split()), "after_words": len(edited.split()),
        "seed": seed,
    }


def build_packet(text: str, edits: list[str], seed: int, page_count: int) -> tuple[bytes, dict]:
    passage = edit_passage(text, edits, seed)
    rng = random.Random(seed)
    rows = [row["generated_text"] for row in development_rows() if row["condition"] == "normal"]
    excerpts = [" ".join(value.split()[:110]) for value in rng.sample(rows, page_count * 2)]
    background = [first + " " + second for first, second in zip(excerpts[::2], excerpts[1::2])]
    slot = rng.randrange(page_count)
    # Leave room for the passage while retaining ordinary text around it.
    background[slot] = " ".join(background[slot].split()[:44])
    pages = benchmark_pages(background, passage["edited"], slot)
    pdf = document_pdf(pages, "Research reading packet")
    truth = {
        "target_page": slot + 1, "page_count": len(pages), "target_words": passage["after_words"],
        "document_words": sum(len(block.split()) for page in pages for block in page),
        "seed": seed,
    }
    return pdf, truth
