"""Generate a new watermarked document from a prompt (SemStamp's original use).

The model writes the text sentence by sentence. For every next sentence it proposes a batch
of candidates, and SemStamp rejection sampling keeps the first one whose LSH region is valid
given the previous sentence. Unlike rewriting, the model is free to choose what to say next,
so candidates spread over many regions and the mark embeds easily.

Sentences are grouped into paragraphs of `per_paragraph` and written to DOCX, TXT and PDF.
Candidates are filtered so the saved document re-splits into exactly the generated sentences:
single complete sentence of 4+ words, not a repeat, and no merge with the previous sentence of
the same paragraph.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Sequence

from ..core import generate_document
from ..common.data_io import run_header
from ..common.text import split_sentences
from .chain import chain_sentences, is_scorable
from .document_io import Block, SourceDocument, read_document, write_docx, write_pdf, write_txt
from .token_check import add_token_checks
from .verify import detect_sentence_list, key_id, make_partition, mode_verdict, sha256_file

STYLE = " Write in plain prose paragraphs, without a title, headings, lists or markdown."


class FilteredGenerator:
    """Wraps a free-running candidate generator and drops candidates that would break the chain."""

    def __init__(self, base, per_paragraph: int = 5):
        self.base, self.per_paragraph = base, per_paragraph
        self.filtered = 0

    def candidates(self, context: Sequence[str], n: int) -> list[str]:
        k = len(context)
        written = list(context[(k // self.per_paragraph) * self.per_paragraph:k])
        out = []
        for c in self.base.candidates(context, n):
            ok = (bool(c) and is_scorable(c) and split_sentences(c) == [c] and c not in context
                  and (not written or split_sentences(" ".join([*written, c])) == [*written, c]))
            out.append(c if ok else "")
            self.filtered += not ok
        return out


def paragraphs(sentences: list[str], per_paragraph: int) -> list[str]:
    return [" ".join(sentences[i:i + per_paragraph]) for i in range(0, len(sentences), per_paragraph)]


def compose_document(prompt: str, out_dir: str | Path, secret_key: str, *, make_generator: Callable[[int], object],
                     encoder, cfg, n_sentences: int = 15, title: str = "", per_paragraph: int = 5,
                     compare: bool = False, log: Callable[[str], None] = print,
                     on_sentence: Callable[[int, int], None] | None = None, stem: str = "generated") -> dict:
    """Write a watermarked document for `prompt`.

    `make_generator(seed)` returns a raw candidate generator for the prompt (LMSentenceGenerator in practice);
    with a token mark it is called as `make_generator(seed, token_cfg=<WatermarkConfig>)`.
    `cfg` is a RewriteConfig (bits, lambda, margin, trial cap, candidates per call, alpha, write_pdf).
    With `compare`, the same prompt is also generated without the watermark and scored as a control.
    """
    if not prompt.strip():
        raise ValueError("Enter a prompt.")
    if not 4 <= n_sentences <= 200:
        raise ValueError("Number of sentences must be between 4 and 200.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sentence_key = cfg.keys(secret_key)[0]      # raw key in "sentence" mode, derived sub-key otherwise
    token_cfg = cfg.token_cfg(secret_key)
    partition = make_partition(encoder, sentence_key, cfg.semstamp(sentence_key))

    def progress(index, res):
        if on_sentence is not None:
            on_sentence(index + 1, n_sentences)
        if index % 5 == 0:
            log(f"  sentence {index + 1}/{n_sentences}: {res.total_attempts} candidates, "
                f"fallbacks {res.fallback_count}, {time.time() - t0:.0f}s")

    gen = FilteredGenerator(make_generator(0, token_cfg=token_cfg) if token_cfg is not None else make_generator(0),
                            per_paragraph)
    result = generate_document(gen, encoder, partition, n_sentences, max_trials=cfg.max_trials, fallback="accept",
                               candidates_per_call=cfg.candidates_per_call,
                               max_empty_calls=max(3, cfg.max_trials // cfg.candidates_per_call + 1),
                               progress=progress, mode=cfg.mode)
    if len(result.sentences) < 2:
        raise RuntimeError("The model produced no usable sentences for this prompt; try rephrasing it.")
    blocks = ([Block("heading", title.strip())] if title.strip() else []) + \
             [Block("prose", p) for p in paragraphs(result.sentences, per_paragraph)]
    source = SourceDocument(out_dir / f"{stem}.prompt", "generated", blocks)
    outputs = {"docx": write_docx(source, blocks, out_dir / f"{stem}.watermarked.docx"),
               "txt": write_txt(blocks, out_dir / f"{stem}.watermarked.txt")}
    if cfg.write_pdf:
        try:
            outputs["pdf"], _ = write_pdf(outputs["docx"], out_dir)
        except Exception as exc:
            log(f"  PDF conversion failed: {exc}")

    saved_chain = chain_sentences(read_document(outputs["docx"]).blocks)
    checks = {"as_saved": detect_sentence_list(saved_chain, encoder, partition, cfg.alpha),
              "wrong_key": detect_sentence_list(saved_chain, encoder,
                                                make_partition(encoder, sentence_key + "|wrong", cfg.semstamp("x")),
                                                cfg.alpha)}
    if "pdf" in outputs:
        checks["pdf_text"] = detect_sentence_list(chain_sentences(read_document(outputs["pdf"]).blocks),
                                                  encoder, partition, cfg.alpha)
    add_token_checks(checks, "\n\n".join(b.text for b in read_document(outputs["docx"]).blocks if b.text.strip()),
                     cfg.keys(secret_key)[1], cfg.token_delta, cfg.token_gamma, cfg.token_context_width, cfg.alpha)
    plain_text = None
    if compare:
        log("  generating the same prompt without the watermark (control)")
        plain = generate_document(FilteredGenerator(make_generator(1), per_paragraph), encoder, None, n_sentences,
                                  candidates_per_call=1, max_trials=10, max_empty_calls=5)
        plain_text = "\n\n".join(paragraphs(plain.sentences, per_paragraph))
        checks["unwatermarked_same_prompt"] = detect_sentence_list(plain.sentences, encoder, partition, cfg.alpha)
        outputs["unwatermarked_txt"] = out_dir / f"{stem}.unwatermarked.txt"
        outputs["unwatermarked_txt"].write_text(plain_text + "\n", encoding="utf-8")

    gen_summary = result.summary()
    gen_summary["constrained_fallbacks"] = sum(1 for a in result.attempts if a.fallback and a.sentence_index > 0)
    gen_summary["fallback_rate"] = gen_summary["constrained_fallbacks"] / max(1, len(result.sentences) - 1)
    gen_summary["candidates_filtered"] = gen.filtered
    report = {
        "prompt": prompt, "title": title, "requested_sentences": n_sentences, "sentences": len(result.sentences),
        "outputs": {k: {"file": Path(v).name, "sha256": sha256_file(v)} for k, v in outputs.items()},
        "key_id": key_id(secret_key), "verdict": mode_verdict(checks, cfg.mode, cfg.alpha), "checks": checks,
        "generation": gen_summary, "config": {k: getattr(cfg, k) for k in ("n_bits", "lmbd", "margin", "max_trials",
                                                                           "candidates_per_call", "alpha", "mode", "token_delta")},
        "environment": run_header(), "seconds": time.time() - t0,
        "text": "\n\n".join(b.text for b in blocks if b.kind == "prose"), "unwatermarked_text": plain_text,
    }
    import json

    report_path = out_dir / f"{stem}.watermarked.report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    report["output_paths"] = {**{k: str(v) for k, v in outputs.items()}, "report": str(report_path)}
    log(f"{stem}: {report['verdict']} (fallback rate {gen_summary['fallback_rate']:.0%}, {report['seconds']:.0f}s)")
    return report
