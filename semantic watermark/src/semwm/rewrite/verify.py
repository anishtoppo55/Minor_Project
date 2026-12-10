"""Verify a document: read it back from disk and run the SemStamp detector.

Needs only the secret key and the sentence encoder (CPU is fine). Optional round
trips convert the file first (DOCX -> PDF -> text, PDF -> OCR) to check that the
mark survives sharing.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from ..common.config import SemStampConfig
from ..core import detect_sentences
from ..semstamp import LSHPartition
from .chain import chain_sentences
from .document_io import read_document, write_pdf


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def key_id(secret_key: str) -> str:
    """Short public fingerprint of the key (SHA-256 prefix); safe to store in reports."""
    return hashlib.sha256(("semwm-key-id|" + secret_key).encode()).hexdigest()[:12]


def make_partition(encoder, secret_key: str, cfg: SemStampConfig | None = None) -> LSHPartition:
    cfg = cfg or SemStampConfig()
    cfg = SemStampConfig(n_bits=cfg.n_bits, lmbd=cfg.lmbd, margin=cfg.margin, secret_key=secret_key,
                         max_trials=cfg.max_trials, fallback=cfg.fallback)
    return LSHPartition(encoder.dimension, cfg)


def _summary(result: dict) -> dict:
    keep = ("sentence_count", "evaluated_transitions", "valid_transitions", "valid_ratio", "expected_ratio",
            "z_score", "p_value", "alpha", "detected", "status")
    return {k: result[k] for k in keep}


def detect_sentence_list(sentences: list[str], encoder, partition, alpha: float = 0.01) -> dict:
    return _summary(detect_sentences(sentences, encoder, partition, alpha))


def explain_sentences(sentences: list[str], encoder, partition) -> list[dict]:
    """Per-sentence detail: its LSH region and whether the transition into it is valid.

    The first sentence only seeds the chain (valid = None). In unwatermarked text about
    `partition.lmbd` of transitions are valid by chance, so single sentences prove nothing.
    """
    sentences = [s for s in sentences if s and s.strip()]
    if not sentences:
        return []
    states = [int(x) for x in partition.states(encoder.encode(sentences))]
    return [{"sentence": s, "region": st,
             "valid": None if i == 0 else st in partition.valid_states(states[i - 1])}
            for i, (s, st) in enumerate(zip(sentences, states))]


def verify_file(path: str | Path, secret_key: str, encoder, alpha: float = 0.01,
                roundtrips: tuple[str, ...] = (), cfg: SemStampConfig | None = None, explain: bool = False) -> dict:
    """Detect on the file as read from disk, plus any requested round trips ("pdf", "ocr")."""
    path = Path(path)
    partition = make_partition(encoder, secret_key, cfg)
    doc = read_document(path)
    report = {"file": str(path), "sha256": sha256_file(path), "key_id": key_id(secret_key),
              "checks": {"as_saved": detect_sentence_list(chain_sentences(doc.blocks), encoder, partition, alpha)}}
    if roundtrips:
        from ..documents.pdf_ocr import available_engine, pdf_ocr

        with tempfile.TemporaryDirectory() as tmp:
            pdf = path
            if path.suffix.lower() == ".docx":
                pdf, tool = write_pdf(path, tmp)
            if "pdf" in roundtrips and pdf.suffix.lower() == ".pdf":
                # Rebuild paragraphs from the extracted text so headings and table cells
                # do not merge into the next sentence.
                report["checks"]["pdf_text"] = detect_sentence_list(
                    chain_sentences(read_document(pdf).blocks), encoder, partition, alpha)
            if "ocr" in roundtrips and pdf.suffix.lower() == ".pdf":
                if available_engine() is None:
                    report["checks"]["ocr"] = {"status": "skipped: no OCR engine installed"}
                else:
                    txt = Path(tmp) / "ocr.txt"
                    txt.write_text(pdf_ocr(pdf, dpi=150), encoding="utf-8")
                    report["checks"]["ocr"] = detect_sentence_list(
                        chain_sentences(read_document(txt).blocks), encoder, partition, alpha)
    report["verdict"] = verdict(report["checks"]["as_saved"])
    if explain:
        report["sentences"] = explain_sentences(chain_sentences(doc.blocks), encoder, partition)
    return report


def verdict(check: dict) -> str:
    if check.get("status") != "ok":
        return f"INCONCLUSIVE: {check.get('status')} ({check.get('evaluated_transitions', 0)} transitions)"
    word = "WATERMARK DETECTED" if check["detected"] else "NOT DETECTED"
    return (f"{word}: {check['valid_transitions']} of {check['evaluated_transitions']} transitions valid "
            f"(chance {check['expected_ratio']:.0%}), p = {check['p_value']:.2e}, alpha = {check['alpha']}")
