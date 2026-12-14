"""Find keyed V0 watermark evidence in a PDF, with page-level locations."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from pypdf import PdfReader

from calibrated import green_count_pmf, upper_tails
from config import MODEL_NAME, WatermarkConfig
from detect import WatermarkDetector
from roundtrip_detect import context_token_counts
from watermark import context_seed, get_green_mask_np, green_list_size

MIN_TOKENS = 48
WINDOW_WIDTHS = (128, 256)
ALPHA = 0.01


@dataclass
class Page:
    text: str
    source: str
    issue: str | None = None


def pdf_text(text: str) -> str:
    """Remove wrapping within paragraphs while preserving blank-line breaks."""
    paragraphs = re.split(r"\n[ \t]*\n+", text.replace("\r\n", "\n").replace("\r", "\n"))
    return "\n\n".join(" ".join(paragraph.split()) for paragraph in paragraphs if paragraph.strip())


def read_pdf(path: Path, ocr: bool = True, dpi: int = 150, max_pages: int | None = None) -> list[Page]:
    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ValueError("Unlock the PDF before scanning.")
    if max_pages is not None and len(reader.pages) > max_pages:
        raise ValueError(f"Choose a PDF with at most {max_pages} pages.")
    pages = []
    image_pages = []
    for number, page in enumerate(reader.pages, 1):
        try:
            text = pdf_text(page.extract_text(extraction_mode="layout") or page.extract_text() or "")
        except Exception:
            text = ""
        if text:
            pages.append(Page(text, "Text layer"))
        else:
            image_pages.append(number)
            pages.append(Page("", "Unavailable", "No readable text layer."))
    if image_pages and ocr:
        read_image_pages(path, pages, image_pages, dpi)
    return pages


def read_image_pages(path: Path, pages: list[Page], numbers: list[int], dpi: int) -> None:
    poppler = shutil.which("pdftoppm")
    if not poppler or not shutil.which("powershell.exe"):
        for number in numbers:
            pages[number - 1].issue = "OCR needs Poppler and Windows PowerShell."
        return

    from prepare_roundtrip import ocr_extract, recognize_pages

    with TemporaryDirectory(prefix="watermark-scan-") as directory:
        temp = Path(directory)
        paths = {}
        for number in numbers:
            prefix = temp / f"page-{number}"
            try:
                subprocess.run(
                    [poppler, "-r", str(dpi), "-f", str(number), "-l", str(number),
                     "-singlefile", "-png", str(path.resolve()), str(prefix)],
                    capture_output=True, check=True, timeout=30,
                )
            except (OSError, subprocess.SubprocessError):
                pages[number - 1].issue = "This page could not be rendered for OCR."
                continue
            image = prefix.with_suffix(".png")
            if image.is_file():
                paths[number] = str(image)
        if not paths:
            return
        try:
            recognized = recognize_pages(list(paths.values()), temp, timeout=180)
        except (OSError, subprocess.SubprocessError):
            for number in paths:
                pages[number - 1].issue = "Windows OCR failed. Check the installed en-US OCR language pack."
            return
        for number, image in paths.items():
            data = recognized.get(image)
            if data:
                result = ocr_extract([data])
                text = pdf_text(result["layout"] or result["raw"])
                if text:
                    pages[number - 1] = Page(text, "Windows OCR")
                    continue
            pages[number - 1].issue = "OCR recovered no text on this page."


def windows(length: int) -> list[tuple[int, int]]:
    """Return predeclared page-bounded token spans, once per distinct interval."""
    if length < MIN_TOKENS:
        return []
    spans = dict.fromkeys([(0, length)])
    for width in WINDOW_WIDTHS:
        if length > width:
            starts = [*range(0, length - width + 1, width // 2), length - width]
            for start in starts:
                spans[(start, start + width)] = None
    return list(spans)


def section_windows(text: str, offsets: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Use paragraph breaks when the extractor preserved their coordinates."""
    separators = list(re.finditer(r"\n{2,}", text))
    if not separators:
        return windows(len(offsets))
    spans = dict.fromkeys(windows(len(offsets)))
    starts = [0, *(match.end() for match in separators)]
    ends = [*(match.start() for match in separators), len(text)]
    for start, end in zip(starts, ends):
        indexes = [i for i, (lo, hi) in enumerate(offsets) if hi > start and lo < end]
        if len(indexes) >= MIN_TOKENS:
            spans[(indexes[0], indexes[-1] + 1)] = None
    return list(spans)


class PdfWatermarkScanner:
    def __init__(self, detector: WatermarkDetector):
        self.detector = detector
        self.cfg = detector.cfg
        self.vocab_size = detector.vocab_size
        self.green_size = green_list_size(self.vocab_size, self.cfg.green_fraction)

        @lru_cache(maxsize=100_000)
        def pair_color(context: tuple[int, ...], token: int) -> bool:
            mask = get_green_mask_np(
                self.vocab_size, context_seed(context, self.cfg.secret_key, self.cfg.hash_mode), self.cfg.green_fraction
            )
            return bool(mask[token])

        self.pair_color = pair_color

    def score(self, pairs: Counter, colors: dict) -> dict:
        follower_counts: dict = Counter()
        green = 0
        for context, token in pairs:
            follower_counts[context] += 1
            green += colors[(context, token)]
        pmf = green_count_pmf(
            [(1,) * size for size in follower_counts.values()], self.vocab_size, self.green_size
        )
        # An underflowed tail is below the practical display range, never literal certainty.
        p_value = max(1e-300, float(upper_tails(pmf)[green]))
        return {"p_value": p_value, "unique_pairs": len(pairs), "green_pairs": green}

    def scan_pages(self, pages: list[Page], alpha: float = ALPHA) -> dict:
        if not 0 < alpha < 1:
            raise ValueError("Alpha must be between 0 and 1.")
        width = self.cfg.context_width
        page_reports, candidates = [], []
        whole_pairs = Counter()
        for number, page in enumerate(pages, 1):
            tokens = self.detector.tokenizer(
                page.text, add_special_tokens=False, return_offsets_mapping=True,
                truncation=False, verbose=False,
            )
            ids = tokens["input_ids"]
            offsets = tokens["offset_mapping"]
            regions = section_windows(page.text, offsets) if len(ids) > width else []
            if page.issue is None and not regions:
                issue = f"Fewer than {max(MIN_TOKENS, width + 1)} usable tokens."
            else:
                issue = page.issue
            page_reports.append({
                "number": number, "text": page.text, "source": page.source, "issue": issue,
                "tokens": len(ids), "regions": 0, "best_region": None,
            })
            # Whole-document evidence also keeps page seams out of token contexts.
            whole_pairs.update(context_token_counts(ids, width))
            for lo, hi in regions:
                if hi - lo <= width:
                    continue
                pairs = context_token_counts(ids[lo:hi], width)
                if pairs:
                    start = min(a for a, _ in offsets[lo:hi])
                    end = max(b for _, b in offsets[lo:hi])
                    candidates.append((number, start, end, pairs))

        # Compute one color per distinct pair and share it across all overlapping candidates.
        colors = {pair: self.pair_color(*pair) for pair in whole_pairs}
        significant_regions = defaultdict(list)
        for number, start, end, pairs in candidates:
            score = self.score(pairs, colors)
            score.update({
                "page": number, "start": start, "end": end,
                "adjusted_p": min(1.0, score["p_value"] * len(candidates)),
            })
            page = page_reports[number - 1]
            page["regions"] += 1
            if page["best_region"] is None or score["p_value"] < page["best_region"]["p_value"]:
                page["best_region"] = score
            if score["adjusted_p"] <= alpha:
                significant_regions[number].append(score)
        best = min((p["best_region"] for p in page_reports if p["best_region"]),
                   key=lambda region: region["p_value"], default=None)
        detected = best is not None and best["adjusted_p"] <= alpha
        highlight = min(significant_regions[best["page"]],
                        key=lambda region: (region["end"] - region["start"], region["p_value"])) if detected else None
        whole = self.score(whole_pairs, colors)
        whole["detected"] = bool(whole_pairs and whole["p_value"] <= alpha)
        return {
            "verdict": "detected" if detected else "no_match" if best else "insufficient_text",
            "document_p": best["adjusted_p"] if best else 1.0,
            "alpha": alpha, "candidate_count": len(candidates),
            "pages_scored": sum(p["regions"] > 0 for p in page_reports),
            "analysis": {
                "context_width": width, "minimum_tokens": max(MIN_TOKENS, width + 1),
                "window_widths": WINDOW_WIDTHS, "expected_green_fraction": self.green_size / self.vocab_size,
            },
            "whole_document": whole, "best_region": best, "highlight_region": highlight, "pages": page_reports,
        }

    def scan_pdf(self, path: Path, ocr: bool = True, max_pages: int | None = None) -> dict:
        start = perf_counter()
        result = self.scan_pages(read_pdf(path, ocr=ocr, max_pages=max_pages))
        result.update({"filename": path.name, "seconds": round(perf_counter() - start, 2)})
        return result

    def scan_docx(self, path: Path, max_sections: int | None = None) -> dict:
        from watermark_docx import read_sections

        start = perf_counter()
        sections = read_sections(path)
        if max_sections is not None and len(sections) > max_sections:
            raise ValueError(f"Choose a DOCX with at most {max_sections} top-level sections.")
        pages = [Page(text, "Word text") for text in sections]
        if not pages:
            pages.append(Page("", "Unavailable", "No readable body paragraphs."))
        result = self.scan_pages(pages)
        result.update({"filename": path.name, "seconds": round(perf_counter() - start, 2),
                       "location_unit": "section"})
        return result


def load_scanner(model: str = MODEL_NAME, cfg: WatermarkConfig | None = None,
                 revision: str | None = None) -> PdfWatermarkScanner:
    """Load the same fast tokenizer files without bringing model weights or Torch into the scanner."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = Path(model)
    if path.is_dir():
        tokenizer_file, config_file = path / "tokenizer.json", path / "config.json"
    else:
        tokenizer_file = hf_hub_download(model, "tokenizer.json", revision=revision)
        config_file = Path(hf_hub_download(model, "config.json", revision=revision))
    tokenizer = Tokenizer.from_file(str(tokenizer_file))

    def encode(text: str, **_kwargs) -> dict:
        result = tokenizer.encode(text, add_special_tokens=False)
        return {"input_ids": result.ids, "offset_mapping": result.offsets}

    vocab_size = json.loads(config_file.read_text(encoding="utf-8"))["vocab_size"]
    return PdfWatermarkScanner(WatermarkDetector(encode, vocab_size, cfg))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--no-ocr", action="store_true", help="Use the PDF text layer only")
    parser.add_argument("--output", type=Path, help="Save results as JSON")
    args = parser.parse_args()
    scanner = load_scanner()
    result = json.dumps(scanner.scan_pdf(args.pdf, ocr=not args.no_ocr), indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
