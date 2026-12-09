"""PDF / image -> text with a real OCR engine.

Engines are tried in order: tesseract (binary + pytesseract) then RapidOCR
(pure pip, ONNX, CPU). If none is installed `OcrUnavailable` is raised; nothing
silently falls back to simulated noise.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


class OcrUnavailable(RuntimeError):
    pass


def available_engine() -> str | None:
    if shutil.which("tesseract"):
        try:
            import pytesseract  # noqa: F401

            return "tesseract"
        except ImportError:
            pass
    try:
        import rapidocr_onnxruntime  # noqa: F401

        return "rapidocr"
    except ImportError:
        return None


def render_pdf(pdf_path: str | Path, out_dir: str | Path, dpi: int = 150) -> list[Path]:
    """Rasterise pages to PNG with pdftoppm."""
    if shutil.which("pdftoppm") is None:
        raise OcrUnavailable("pdftoppm (poppler) is not installed")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / "page"
    subprocess.run(["pdftoppm", "-r", str(dpi), "-png", str(pdf_path), str(prefix)], check=True, timeout=300)
    return sorted(out_dir.glob("page*.png"))


def ocr_image(path: str | Path, engine: str | None = None, _cache: dict = {}) -> str:
    engine = engine or available_engine()
    if engine is None:
        raise OcrUnavailable("no OCR engine: install tesseract + pytesseract, or `pip install rapidocr-onnxruntime`")
    if engine == "tesseract":
        import pytesseract
        from PIL import Image

        return pytesseract.image_to_string(Image.open(path))
    if "rapid" not in _cache:
        from rapidocr_onnxruntime import RapidOCR

        _cache["rapid"] = RapidOCR()
    result, _ = _cache["rapid"](str(path))
    if not result:
        return ""
    # Group detected boxes into lines by vertical position, then read left to right.
    boxes = sorted(((min(p[1] for p in box), min(p[0] for p in box), txt) for box, txt, _ in result))
    lines: list[list[tuple[float, str]]] = []
    last_y = None
    for y, x, txt in boxes:
        if last_y is None or abs(y - last_y) > 12:
            lines.append([])
            last_y = y
        lines[-1].append((x, txt))
    return "\n".join(" ".join(t for _, t in sorted(line)) for line in lines)


def pdf_ocr(pdf_path: str | Path, dpi: int = 150, engine: str | None = None) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        pages = render_pdf(pdf_path, tmp, dpi)
        return "\n".join(ocr_image(p, engine) for p in pages)
