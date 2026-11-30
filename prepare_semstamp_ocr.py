"""Rasterize the released SemStamp passages and preserve the recognized text."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from prepare_roundtrip import FONT, ocr_extract, recognize_pages, write_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--qa-dir", type=Path)
    args = parser.parse_args()
    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    pdfmetrics.registerFont(TTFont(FONT, str(args.font)))
    requests = []
    if args.qa_dir is not None:
        args.qa_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="semstamp-ocr-") as temp:
        directory = Path(temp)
        for source in sources:
            name = f"{source['class']}-{source['row']}"
            pdf = directory / f"{name}.pdf"
            write_pdf(pdf, " ".join(source["source"]), columns=2)
            for dpi in (150, 96):
                profile = f"{dpi}dpi"
                sample_id = f"{name}-{profile}"
                prefix = directory / sample_id
                subprocess.run(["pdftoppm", "-r", str(dpi), "-png", str(pdf), str(prefix)], check=True)
                pages = sorted(directory.glob(f"{sample_id}-*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
                if not pages:
                    raise RuntimeError(f"Poppler produced no images for {sample_id}")
                if args.qa_dir is not None and source == sources[0]:
                    for page in pages:
                        shutil.copy2(page, args.qa_dir / page.name)
                requests.append((dict(source, id=sample_id, profile=profile), [str(page) for page in pages]))
        results = recognize_pages([path for _, paths in requests for path in paths], directory)
        rows = [dict(source, ocr=ocr_extract([results[path] for path in paths])["layout"].strip())
                for source, paths in requests]
    if any(not row["ocr"] for row in rows):
        raise RuntimeError("an OCR fixture produced no recognized text")
    args.output.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared {len(rows)} OCR variants from {len(sources)} source passages", flush=True)


if __name__ == "__main__":
    main()
