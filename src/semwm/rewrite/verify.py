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
    from ..keys import key_id as _key_id

    return _key_id(secret_key)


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


def _plain_text(doc) -> str:
    return "\n\n".join(b.text for b in doc.blocks if b.text and b.text.strip())


def _p_or_none(check: dict) -> float | None:
    return float(check["p_value"]) if check.get("status") == "ok" and "p_value" in check else None


def verify_file(path: str | Path, secret_key: str, encoder, alpha: float = 0.01,
                roundtrips: tuple[str, ...] = (), cfg: SemStampConfig | None = None, explain: bool = False,
                mode: str = "sentence", token_delta: float = 2.0, token_gamma: float = 0.5,
                token_context_width: int = 4, scan_regions: bool = True) -> dict:
    """Detect on the file as read from disk, plus any requested round trips ("pdf", "ocr").

    `mode` says which marks to check: "sentence" (default, the original behavior, raw key),
    "token", "both" (derived sub-keys), or "auto" (unknown: the sentence mark is tried with the
    raw key and with the derived one, and the smaller p is doubled for the two tries).
    The result's "marks" holds p_token, p_sentence and p_combined (None when not applicable);
    p_combined = min(1, 2 * min(p_token, p_sentence)).
    """
    from ..keys import derive_subkeys
    from .token_check import combined_p, token_detect

    if mode not in ("sentence", "token", "both", "auto"):
        raise ValueError("mode must be 'sentence', 'token', 'both' or 'auto'")
    path = Path(path)
    doc = read_document(path)
    sentences = chain_sentences(doc.blocks)
    derived_sentence_key, token_key = derive_subkeys(secret_key)
    report = {"file": str(path), "sha256": sha256_file(path), "key_id": key_id(secret_key), "mode": mode,
              "checks": {}}

    # Sentence mark
    sentence_check, p_sentence = None, None
    if mode in ("sentence", "both", "auto"):
        keys = {"sentence": [secret_key], "both": [derived_sentence_key],
                "auto": [secret_key, derived_sentence_key]}[mode]
        results = [detect_sentence_list(sentences, encoder, make_partition(encoder, k, cfg), alpha) for k in keys]
        best = min(range(len(results)), key=lambda i: results[i].get("p_value", 2.0) if results[i].get("status") == "ok" else 2.0)
        sentence_check, sentence_key = results[best], keys[best]
        p_sentence = _p_or_none(sentence_check)
        if p_sentence is not None and len(keys) > 1:
            p_sentence = min(1.0, p_sentence * len(keys))
        report["checks"]["as_saved"] = sentence_check
    else:
        sentence_key = derived_sentence_key
        report["checks"]["as_saved"] = {"status": "not_applicable"}

    # Token mark
    token_check, p_token = None, None
    if mode in ("token", "both", "auto"):
        from .token_check import scan_pdf_regions

        try:
            token_check = token_detect(_plain_text(doc), token_key, token_delta, token_gamma,
                                       token_context_width, alpha)
            p_token = float(token_check["p_value"]) if token_check["status"] == "ok" else None
        except (OSError, KeyError, ImportError) as exc:  # tokenizer files missing
            token_check = {"status": f"unavailable: {exc}"}
        if scan_regions and path.suffix.lower() == ".pdf" and token_check.get("status") != "unavailable":
            try:
                scan = scan_pdf_regions(path, token_key, token_delta, token_gamma, token_context_width, alpha)
                report["best_region"] = scan["best_region_summary"]
                report["region_scan"] = {k: scan[k] for k in ("verdict", "document_p", "candidate_count", "pages_scored")}
            except Exception as exc:  # the whole-text test above still stands
                report["region_scan"] = {"status": f"unavailable: {exc}"}
        report["checks"]["token"] = token_check
    report["marks"] = {"p_token": p_token, "p_sentence": p_sentence, "p_combined": combined_p(p_token, p_sentence),
                       "alpha": alpha}
    # Combined verdict: either mark, or the Bonferroni combination, is below alpha.
    pc = report["marks"]["p_combined"]
    report["marks"]["detected"] = bool(pc is not None and pc <= alpha)

    token_usable = token_check is not None and token_check.get("status") in ("ok", "insufficient_evidence")
    if roundtrips and (sentence_check is not None or token_usable):
        from ..documents.pdf_ocr import available_engine, pdf_ocr

        partition = make_partition(encoder, sentence_key, cfg)

        def score(name: str, blocks, text: str) -> None:
            if sentence_check is not None:
                report["checks"][name] = detect_sentence_list(chain_sentences(blocks), encoder, partition, alpha)
            if token_usable:
                report["checks"][f"{name}_token"] = token_detect(text, token_key, token_delta, token_gamma,
                                                                 token_context_width, alpha)

        with tempfile.TemporaryDirectory() as tmp:
            pdf = path
            if path.suffix.lower() == ".docx":
                pdf, tool = write_pdf(path, tmp)
            if "pdf" in roundtrips and pdf.suffix.lower() == ".pdf":
                # Rebuild paragraphs from the extracted text so headings and table cells
                # do not merge into the next sentence.
                pdf_doc = read_document(pdf)
                score("pdf_text", pdf_doc.blocks, _plain_text(pdf_doc))
            if "ocr" in roundtrips and pdf.suffix.lower() == ".pdf":
                if available_engine() is None:
                    report["checks"]["ocr"] = {"status": "skipped: no OCR engine installed"}
                else:
                    txt = Path(tmp) / "ocr.txt"
                    txt.write_text(pdf_ocr(pdf, dpi=150), encoding="utf-8")
                    ocr_doc = read_document(txt)
                    score("ocr", ocr_doc.blocks, _plain_text(ocr_doc))
    elif roundtrips:
        report["checks"]["roundtrips"] = {"status": "skipped: no mark could be checked in this file"}
    report["verdict"] = verdict(sentence_check) if mode == "sentence" and sentence_check is not None \
        else combined_verdict(report["marks"])
    if explain:
        report["sentences"] = explain_sentences(sentences, encoder, make_partition(encoder, sentence_key, cfg))
    return report


def combined_verdict(marks: dict) -> str:
    pc = marks.get("p_combined")
    if pc is None:
        return "INCONCLUSIVE: not enough text for any mark"
    word = "WATERMARK DETECTED" if marks["detected"] else "NOT DETECTED"
    return f"{word}: combined p = {pc:.2e}, alpha = {marks['alpha']}"


def mode_verdict(checks: dict, mode: str, alpha: float) -> str:
    """Headline for a generation report: the sentence test in "sentence" mode, else the combined one."""
    if mode == "sentence":
        return verdict(checks["as_saved"])
    from .token_check import combined_p

    p_tok = _p_or_none(checks.get("token") or {}) if (checks.get("token") or {}).get("status") == "ok" else None
    p_sen = _p_or_none(checks["as_saved"]) if mode == "both" else None
    pc = combined_p(p_tok, p_sen)
    return combined_verdict({"p_combined": pc, "alpha": alpha, "detected": bool(pc is not None and pc <= alpha)})


def verdict(check: dict) -> str:
    if check.get("status") != "ok":
        return f"INCONCLUSIVE: {check.get('status')} ({check.get('evaluated_transitions', 0)} transitions)"
    word = "WATERMARK DETECTED" if check["detected"] else "NOT DETECTED"
    return (f"{word}: {check['valid_transitions']} of {check['evaluated_transitions']} transitions valid "
            f"(chance {check['expected_ratio']:.0%}), p = {check['p_value']:.2e}, alpha = {check['alpha']}")
