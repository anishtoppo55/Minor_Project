"""Watermark a document with SemStamp by grounded rewriting.

    read -> plan -> rewrite with SemStamp rejection sampling -> write DOCX/PDF/TXT
         -> re-read the saved DOCX and detect -> controls -> robustness checks -> report

Controls in every report:
  source_document  the unwatermarked input scored with the same key (should not be detected)
  wrong_key        the output scored with an unrelated key (should not be detected)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..attacks import apply_attack
from ..common.config import SemStampConfig
from ..common.data_io import run_header
from ..core import generate_document
from .chain import chain_sentences, scorable_sentences
from .document_io import Block, read_document, write_docx, write_pdf, write_txt
from .grounded import RewritePlan, make_plan, numbers
from ..keys import mode_keys
from .token_check import add_token_checks
from .verify import detect_sentence_list, key_id, make_partition, mode_verdict, sha256_file


@dataclass
class RewriteConfig:
    n_bits: int = 3
    lmbd: float = 0.25
    margin: float = 0.02             # official README value
    max_trials: int = 100            # official MAX_TRIALS
    candidates_per_call: int = 16
    max_sentences_per_block: int = 12
    min_similarity: float = 0.6      # candidate vs the fact it restates, evaluation encoder
    fidelity_warn: float = 0.75      # flag rewritten paragraphs below this similarity
    alpha: float = 0.01
    write_pdf: bool = True
    # Token mark (KGW green list applied while the model writes). "sentence" keeps the old behavior.
    mode: str = "sentence"           # "sentence" | "token" | "both"
    token_delta: float = 2.0
    token_gamma: float = 0.5
    token_context_width: int = 4

    def keys(self, secret_key: str) -> tuple[str, str | None]:
        """(sentence key, token key or None) for this mode; see `semwm.keys.derive_subkeys`."""
        return mode_keys(secret_key, self.mode)

    def token_cfg(self, secret_key: str):
        """kgw_baseline WatermarkConfig for the token mark, or None when the mode has none."""
        token_key = self.keys(secret_key)[1]
        if token_key is None or self.token_delta == 0:
            return None
        from ..kgw.adapter import make_kgw_config

        return make_kgw_config(secret_key=token_key, delta=self.token_delta, gamma=self.token_gamma,
                               context_width=self.token_context_width)

    def semstamp(self, secret_key: str) -> SemStampConfig:
        return SemStampConfig(n_bits=self.n_bits, lmbd=self.lmbd, margin=self.margin, secret_key=secret_key,
                              max_trials=self.max_trials, fallback="accept")


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def assemble(blocks: list[Block], plan: RewritePlan, sentences: list[str]) -> list[Block]:
    """Put the generated sentences back into the prose blocks, in order."""
    out, j = [], 0
    for b in blocks:
        if b.kind != "prose":
            out.append(b)
            continue
        start, n = plan.offset[j], plan.targets[j]
        out.append(Block("prose", " ".join(sentences[start:start + n]), b.index, b.style))
        j += 1
    return out


def watermark_file(in_path: str | Path, out_dir: str | Path, secret_key: str, *, make_generator: Callable,
                   encoder, eval_encoder=None, cfg: RewriteConfig | None = None, paraphraser=None,
                   log: Callable[[str], None] = print, extra_meta: dict | None = None,
                   on_sentence: Callable[[int, int], None] | None = None) -> dict:
    """Rewrite `in_path` with a SemStamp watermark and write outputs plus `<stem>.report.json`.

    `make_generator(plan)` returns a candidate generator (GroundedGenerator in practice). When the
    config has a token mark it is called as `make_generator(plan, token_cfg=<WatermarkConfig>)`.
    `paraphraser` (LLMParaphraser, optional) adds LLM-paraphrase robustness checks.
    `on_sentence(done, total)` is called after every accepted sentence (for progress bars).
    """
    cfg = cfg or RewriteConfig()
    in_path, out_dir = Path(in_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    source = read_document(in_path)
    prose = [b for b in source.blocks if b.kind == "prose"]
    if not prose:
        raise ValueError(f"{in_path.name}: no prose paragraphs with complete sentences to watermark")
    plan = make_plan([b.text for b in prose], cfg.max_sentences_per_block)
    sentence_key = cfg.keys(secret_key)[0]      # raw key in "sentence" mode, derived sub-key otherwise
    token_cfg = cfg.token_cfg(secret_key)
    partition = make_partition(encoder, sentence_key, cfg.semstamp(sentence_key))
    log(f"{in_path.name}: {len(prose)} paragraphs, {plan.total} sentences to write")

    source_sentences = [s for fs in plan.facts for s in fs]

    def default_fallback(index: int, written: list[str]) -> str:
        # No usable candidate at all: keep a source sentence from the same paragraph (flagged).
        j, i = plan.locate(index)
        return plan.facts[j][min(i, len(plan.facts[j]) - 1)]

    def progress(index: int, res) -> None:
        if on_sentence is not None:
            on_sentence(index + 1, plan.total)
        a = res.attempts[-1]
        if index % 5 == 0 or a.fallback:
            log(f"  sentence {index + 1}/{plan.total}: {res.total_attempts} candidates so far, "
                f"fallbacks {res.fallback_count}, {time.time() - t0:.0f}s")

    generator = make_generator(plan, token_cfg=token_cfg) if token_cfg is not None else make_generator(plan)
    fallback_text = getattr(generator, "fallback_text", default_fallback)
    result = generate_document(generator, encoder, partition, plan.total, max_trials=cfg.max_trials,
                               fallback="accept", candidates_per_call=cfg.candidates_per_call,
                               max_empty_calls=max(3, cfg.max_trials // cfg.candidates_per_call + 1),
                               fallback_text=fallback_text, progress=progress, mode=cfg.mode)
    new_blocks = assemble(source.blocks, plan, result.sentences)

    stem = in_path.stem + ".watermarked"
    outputs = {"docx": write_docx(source, new_blocks, out_dir / f"{stem}.docx"),
               "txt": write_txt(new_blocks, out_dir / f"{stem}.txt")}
    if cfg.write_pdf:
        try:
            outputs["pdf"], _ = write_pdf(outputs["docx"], out_dir)
        except Exception as exc:  # PDF is optional; DOCX and TXT are the primary outputs
            log(f"  PDF conversion failed: {exc}")

    # Detection on the saved DOCX, read back from disk (the real check).
    saved = read_document(outputs["docx"])
    saved_chain = chain_sentences(saved.blocks)
    checks = {
        "as_saved": detect_sentence_list(saved_chain, encoder, partition, cfg.alpha),
        "source_document": detect_sentence_list(source_sentences, encoder, partition, cfg.alpha),
        "wrong_key": detect_sentence_list(saved_chain, encoder,
                                          make_partition(encoder, sentence_key + "|wrong", cfg.semstamp("x")), cfg.alpha),
    }
    if "pdf" in outputs:
        checks["pdf_text"] = detect_sentence_list(chain_sentences(read_document(outputs["pdf"]).blocks),
                                                  encoder, partition, cfg.alpha)
    add_token_checks(checks, "\n\n".join(b.text for b in saved.blocks if b.text.strip()),
                     cfg.keys(secret_key)[1], cfg.token_delta, cfg.token_gamma, cfg.token_context_width, cfg.alpha)
    for attack in ("reorder_30", "delete_20", "synonym_10", "ocr_sim_2"):
        out = apply_attack(attack, saved_chain, seed=1)
        sents = out.sentences if out.sentences is not None else scorable_sentences(out.text)
        checks[f"attack:{attack}"] = detect_sentence_list(sents, encoder, partition, cfg.alpha)
    if paraphraser is not None:
        # Paraphrase paragraph by paragraph so long documents are not cut off by the token limit.
        paragraphs = [b.text for b in new_blocks if b.kind == "prose"]
        for level in ("P1", "P2"):
            paras = paraphraser.paraphrase(paragraphs, level)
            sents = [s for t in paras for s in scorable_sentences(t)]
            checks[f"paraphrase:{level}"] = detect_sentence_list(sents, encoder, partition, cfg.alpha)

    # Fidelity: each rewritten paragraph against its source.
    fidelity = []
    for j, b in enumerate(prose):
        new = " ".join(result.sentences[plan.offset[j]:plan.offset[j] + plan.targets[j]])
        sim = _cos(*eval_encoder.encode([b.text, new])) if eval_encoder is not None else float("nan")
        fidelity.append({"paragraph": j, "similarity": sim, "missing_numbers": sorted(numbers(b.text) - numbers(new)),
                         "flag": bool(sim == sim and sim < cfg.fidelity_warn), "source": b.text, "rewrite": new})

    gen = result.summary()
    # Fallbacks among constrained sentences (the first sentence only seeds the chain).
    gen["constrained_fallbacks"] = sum(1 for a in result.attempts if a.fallback and a.sentence_index > 0)
    gen["fallback_rate"] = gen["constrained_fallbacks"] / max(1, plan.total - 1)
    gen["candidates_filtered"] = getattr(generator, "filtered", None)
    gen["filter_reasons"] = dict(getattr(generator, "reasons", {}) or {})
    report = {
        "input": {"file": in_path.name, "format": source.fmt, "sha256": sha256_file(in_path),
                  "paragraphs": len(prose), "sentences": len(source_sentences)},
        "outputs": {k: {"file": Path(v).name, "sha256": sha256_file(v)} for k, v in outputs.items()},
        "key_id": key_id(secret_key),
        "verdict": mode_verdict(checks, cfg.mode, cfg.alpha),
        "checks": checks,
        "generation": gen,
        "fidelity": {"mean_similarity": float(np.nanmean([f["similarity"] for f in fidelity])),
                     "flagged_paragraphs": [f["paragraph"] for f in fidelity if f["flag"]],
                     "paragraphs_missing_numbers": [f["paragraph"] for f in fidelity if f["missing_numbers"]]},
        "config": asdict(cfg),
        "environment": run_header(**(extra_meta or {})),
        "seconds": time.time() - t0,
    }
    (out_dir / f"{stem}.report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    write_side_by_side(fidelity, report, out_dir / f"{stem}.review.md")
    log(f"{in_path.name}: {report['verdict']}  (fallback rate {gen['fallback_rate']:.0%}, {report['seconds']:.0f}s)")
    report["output_paths"] = {k: str(v) for k, v in outputs.items()}
    report["review_path"] = str(out_dir / f"{stem}.review.md")
    return report


def write_side_by_side(fidelity: list[dict], report: dict, path: Path) -> None:
    """Markdown for a human check of meaning: source and rewrite for every paragraph."""
    lines = [f"# Review: {report['input']['file']}", "", f"**{report['verdict']}**", "",
             f"Mean paragraph similarity {report['fidelity']['mean_similarity']:.2f}; "
             f"fallback rate {report['generation']['fallback_rate']:.0%}. "
             "Check every paragraph for changed or missing facts before using the rewrite.", ""]
    for f in fidelity:
        flag = " (CHECK)" if f["flag"] or f["missing_numbers"] else ""
        lines += [f"## Paragraph {f['paragraph'] + 1}: similarity {f['similarity']:.2f}{flag}", ""]
        if f["missing_numbers"]:
            lines += [f"Numbers missing from the rewrite: {', '.join(f['missing_numbers'])}", ""]
        lines += ["**Source**", "", f["source"], "", "**Rewrite**", "", f["rewrite"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")
