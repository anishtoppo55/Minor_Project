"""DOCX -> PDF with LibreOffice (real conversion), or reportlab as a fallback renderer."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


def libreoffice_available() -> bool:
    return shutil.which("soffice") is not None or shutil.which("libreoffice") is not None


def docx_to_pdf(docx_path: str | Path, out_dir: str | Path, timeout: int = 180) -> Path:
    """Convert with `soffice --headless`. Raises RuntimeError if LibreOffice fails."""
    exe = shutil.which("soffice") or shutil.which("libreoffice")
    if exe is None:
        raise RuntimeError("LibreOffice is not installed")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as profile:  # private profile avoids lock-file clashes
        cmd = [exe, f"-env:UserInstallation=file://{profile}", "--headless", "--convert-to", "pdf",
               "--outdir", str(out_dir), str(docx_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    pdf = out_dir / (Path(docx_path).stem + ".pdf")
    if proc.returncode != 0 or not pdf.exists():
        raise RuntimeError(f"LibreOffice conversion failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return pdf


def text_to_pdf(text: str, path: str | Path, columns: int = 1, font_size: float = 11.0) -> Path:
    """Render plain text to PDF with reportlab (one or two text columns)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph
    from xml.sax.saxutils import escape

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = A4
    margin, gap = 50, 20
    col_w = (width - 2 * margin - gap * (columns - 1)) / columns
    frames = [Frame(margin + i * (col_w + gap), margin, col_w, height - 2 * margin, id=f"c{i}") for i in range(columns)]
    doc = BaseDocTemplate(str(path), pagesize=A4)
    doc.addPageTemplates([PageTemplate(id="main", frames=frames)])
    style = ParagraphStyle("body", fontName="Times-Roman", fontSize=font_size, leading=font_size * 1.35)
    doc.build([Paragraph(escape(p), style) for p in text.split("\n") if p.strip()])
    return path
