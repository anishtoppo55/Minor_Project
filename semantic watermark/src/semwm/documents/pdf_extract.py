"""PDF -> text with poppler's pdftotext or pypdf."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def pdf_to_text(path: str | Path, tool: str = "pdftotext") -> str:
    """tool: "pdftotext" (poppler, reading-order aware), "pdftotext-raw" or "pypdf"."""
    if tool.startswith("pdftotext") and shutil.which("pdftotext"):
        args = ["pdftotext", "-raw"] if tool == "pdftotext-raw" else ["pdftotext"]
        proc = subprocess.run([*args, str(path), "-"], capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip())
        return proc.stdout
    from pypdf import PdfReader

    return "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)


def dehyphenate_and_join(text: str) -> str:
    """Join line-wrapped extraction into running text: repair `exam-\\nple`, turn newlines into spaces."""
    import re

    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\s*\n\s*", " ", text).strip()
