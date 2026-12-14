"""Measure the hybrid (token + sentence) watermark on CPU.

    python scripts/run_hybrid_eval.py generate --max-sentences 54      # slow, resumable
    python scripts/run_hybrid_eval.py evaluate                         # attacks + detection, resumable
    python scripts/run_hybrid_eval.py report                           # writes results/hybrid/RESULTS.md

Every (document, mode) pair is written once with the real generator (modes: sentence, token, both).
Finished pairs are found again from `<work>/<doc>/<mode>/*.report.json`, so the job can be killed
and restarted. `evaluate` caches per-output results in `<out>/eval_cache.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semwm.common import config as C  # noqa: E402
from semwm.common.config import SemStampConfig  # noqa: E402
from semwm.keys import derive_subkeys  # noqa: E402

KEY = "hybrid-eval-secret-key-001"
WRONG_KEYS = [f"unrelated-wrong-key-{i:02d}" for i in range(10)]
MODES = ("sentence", "token", "both")
N_BITS, LMBD, MARGIN, DELTA, GAMMA, CW, ALPHA = 4, 0.25, 0.0, 2.0, 0.5, 4, 0.01
SEMCFG = SemStampConfig(n_bits=N_BITS, lmbd=LMBD, margin=MARGIN)
ATTACKS = ["none", "pdf", "ocr", "reorder_30", "reorder_100", "delete_20", "delete_40", "synonym_10", "synonym_30",
           "edit_reword", "edit_shorten", "edit_reorder", "bury_30_pages"]
PPL_PROMPT = "Write a clear, factual document."


def _ensure_fixtures():
    """Parth's localization_fixtures (apply_edit, document_pdf, development_rows)."""
    from semwm.kgw.adapter import _ensure_parent_on_path

    _ensure_parent_on_path()
    import localization_fixtures

    # Parth's experiments/baseline_results.csv (unmarked pages used as background text), copied here.
    csv_path = ROOT / "results/hybrid/inputs/baseline_results.csv"

    def development_rows():
        with csv_path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    localization_fixtures.development_rows = development_rows
    return localization_fixtures


def doc_list() -> list[Path]:
    return [ROOT / "examples/demo/rainwater_harvesting.docx", *sorted((ROOT / "examples/sweep").iterdir())]


def truncated_input(doc: Path, work: Path, max_sentences: int | None) -> Path:
    """A .txt copy holding the first paragraphs whose planned sentences total at most `max_sentences`."""
    from semwm.rewrite.document_io import read_document
    from semwm.rewrite.grounded import make_plan

    work.mkdir(parents=True, exist_ok=True)
    out = work / f"{doc.stem}.txt"
    if out.exists():
        return out
    prose = [b.text for b in read_document(doc).blocks if b.kind == "prose"]
    keep = len(prose)
    if max_sentences is not None:
        # Whole paragraphs only: the largest prefix within the cap, or the shortest prefix with at
        # least 10 sentences when the first paragraphs are short of that.
        fits = [k for k in range(1, len(prose) + 1) if make_plan(prose[:k], 12).total <= max_sentences]
        keep = fits[-1] if fits and make_plan(prose[:fits[-1]], 12).total >= 10 else next(
            (k for k in range(1, len(prose) + 1) if make_plan(prose[:k], 12).total >= 10), len(prose))
    out.write_text("\n\n".join(prose[:keep]) + "\n", encoding="utf-8")
    return out


def out_dir_for(args, doc: Path, mode: str) -> Path:
    return Path(args.work) / doc.stem / mode


def report_of(d: Path) -> Path | None:
    hits = sorted(d.glob("*.watermarked.report.json"))
    return hits[0] if hits else None


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------ generate
def cmd_generate(args) -> None:
    from semwm.encoders.sentence_encoder import SentenceEncoder
    from semwm.generation import load_lm
    from semwm.rewrite.grounded import GroundedGenerator
    from semwm.rewrite.pipeline import RewriteConfig, watermark_file

    docs = [d for d in doc_list() if not args.docs or d.stem in args.docs]
    model, tok = load_lm(C.GENERATOR_PATH, device="cpu", threads=args.threads)
    encoder = SentenceEncoder(C.ENCODER_PATH, device="cpu")
    eval_encoder = SentenceEncoder(C.EVAL_ENCODER_PATH, device="cpu")

    def make_generator(plan, token_cfg=None):
        return GroundedGenerator(model, tok, plan, eval_encoder=eval_encoder, min_similarity=0.6,
                                 temperature=0.9, seed=0, token_cfg=token_cfg)

    for doc in docs:
        src = truncated_input(doc, Path(args.work) / "_inputs", args.max_sentences if doc.stem != "rainwater_harvesting"
                              else args.rainwater_sentences)
        for mode in MODES:
            d = out_dir_for(args, doc, mode)
            if report_of(d):
                log(f"skip {doc.stem}/{mode} (done)")
                continue
            cfg = RewriteConfig(n_bits=N_BITS, lmbd=LMBD, margin=MARGIN, mode=mode, token_delta=DELTA,
                                token_gamma=GAMMA, token_context_width=CW, alpha=ALPHA, write_pdf=True)
            log(f"start {doc.stem}/{mode}")
            watermark_file(src, d, KEY, make_generator=make_generator, encoder=encoder, eval_encoder=eval_encoder,
                           cfg=cfg, log=lambda m: log("  " + m))
            log(f"done {doc.stem}/{mode}")


# ------------------------------------------------------------------ evaluate
def combine(p_t, p_s):
    from semwm.rewrite.token_check import combined_p

    return combined_p(p_t, p_s)


def sentence_p(sentences, encoder, key):
    from semwm.rewrite.verify import detect_sentence_list, make_partition

    r = detect_sentence_list(sentences, encoder, make_partition(encoder, key, SEMCFG), ALPHA)
    return float(r["p_value"]) if r.get("status") == "ok" and "p_value" in r else None


def token_p(text, key):
    from semwm.rewrite.token_check import token_detect

    r = token_detect(text, key, DELTA, GAMMA, CW, ALPHA)
    return float(r["p_value"]) if r.get("status") == "ok" else None


def score(text, sentences, mode, encoder, key=KEY, token_p_override=None) -> dict:
    """p-values of the token mark, the sentence mark and the combination, for a mode's sub-keys."""
    sentence_key, token_key = (key, derive_subkeys(key)[1]) if mode == "sentence" else derive_subkeys(key)
    pt = token_p_override if token_p_override is not None else token_p(text, token_key)
    ps = sentence_p(sentences, encoder, sentence_key)
    applicable = {"sentence": (None, ps), "token": (pt, None), "both": (pt, ps)}[mode]
    return {"p_token": pt, "p_sentence": ps, "p_combined": combine(*applicable),
            "p_combined_both_marks": combine(pt, ps)}


def attack_variants(text_sentences, pdf_path, tmp: Path) -> dict[str, tuple[str, list[str]]]:
    """name -> (text, sentences) for every attack except burying (handled separately)."""
    from semwm.attacks import apply_attack
    from semwm.documents.pdf_extract import pdf_to_text
    from semwm.documents.pdf_ocr import pdf_ocr
    from semwm.rewrite.chain import scorable_sentences
    from semwm.common.text import join_sentences

    out = {}
    base_text = join_sentences(text_sentences)
    out["none"] = (base_text, list(text_sentences))
    pdf_text = pdf_to_text(pdf_path)
    out["pdf"] = (pdf_text, scorable_sentences(pdf_text))
    ocr_text = pdf_ocr(pdf_path, dpi=150)
    out["ocr"] = (ocr_text, scorable_sentences(ocr_text))
    for name in ("reorder_30", "reorder_100", "delete_20", "delete_40", "synonym_10", "synonym_30"):
        a = apply_attack(name, text_sentences, seed=1)
        out[name] = (a.text, a.sentences if a.sentences is not None else scorable_sentences(a.text))
    fx = _ensure_fixtures()
    for family in ("reword", "shorten", "reorder"):
        edited, _ = fx.apply_edit(base_text, family, 1)
        out[f"edit_{family}"] = (edited, scorable_sentences(edited))
    return out


def bury(text: str, tokkey: str, tmp: Path, slot: int = 10) -> dict:
    """Hide `text` across consecutive pages of a 30 page PDF of unrelated text; scan it with Parth's scanner."""
    from semwm.rewrite.token_check import scan_pdf_regions

    fx = _ensure_fixtures()
    rows = fx.development_rows()
    normals = [r["generated_text"] for r in rows if r["condition"] == "normal"]
    words = text.split()
    per_page = 170
    chunks = [" ".join(words[i:i + per_page]) for i in range(0, len(words), per_page)]
    pages = [[normals[i]] for i in range(30)]
    for k, chunk in enumerate(chunks[:12]):
        pages[slot + k] = [chunk]
    pdf = tmp / "buried.pdf"
    pdf.write_bytes(fx.document_pdf(pages, "Field notes and reference examples"))
    scan = scan_pdf_regions(pdf, tokkey, DELTA, GAMMA, CW, ALPHA)
    region = scan.get("best_region_summary") or {}
    return {"pdf": pdf, "region_p": region.get("adjusted_p"), "region_page": region.get("page"),
            "target_pages": [slot + 1, slot + len(chunks[:12])], "scan_verdict": scan.get("verdict")}


def eval_output(args, doc: Path, mode: str, encoder, model, tok) -> dict:
    from semwm.documents.pdf_extract import pdf_to_text
    from semwm.evaluation.quality_metrics import conditional_perplexity
    from semwm.rewrite.chain import chain_sentences, scorable_sentences
    from semwm.rewrite.document_io import read_document

    d = out_dir_for(args, doc, mode)
    rep = json.loads(report_of(d).read_text(encoding="utf-8"))
    stem = report_of(d).name.replace(".report.json", "")
    docx, pdf = d / f"{stem}.docx", d / f"{stem}.pdf"
    saved = read_document(docx)
    sentences = chain_sentences(saved.blocks)
    text = "\n\n".join(b.text for b in saved.blocks if b.text.strip())
    src_text = (Path(args.work) / "_inputs" / f"{doc.stem}.txt").read_text(encoding="utf-8")
    src_sents = scorable_sentences(src_text)
    res = {"doc": doc.stem, "mode": mode, "sentences": rep["generation"].get("sentence_count", len(sentences)),
           "generation": rep["generation"], "seconds": rep["seconds"], "attacks": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, (t, s) in attack_variants(sentences, pdf, tmp).items():
            res["attacks"][name] = score(t, s, mode, encoder)
        tk = derive_subkeys(KEY)[1] if mode != "sentence" else derive_subkeys(KEY)[1]
        b = bury(text, tk, tmp)
        whole = pdf_to_text(b["pdf"])
        sc = score(whole, scorable_sentences(whole), mode, encoder, token_p_override=None)
        # token p of the buried passage: Parth's page/window search (Bonferroni inside the scanner);
        # the sentence mark has no region search, so it is the whole-PDF test (diluted by the 29 other pages).
        pt, ps = b["region_p"], sc["p_sentence"]
        applicable = {"sentence": (None, ps), "token": (pt, None), "both": (pt, ps)}[mode]
        res["attacks"]["bury_30_pages"] = {"p_token": pt, "p_sentence": ps, "p_combined": combine(*applicable),
                                           "p_combined_both_marks": combine(pt, ps), "p_token_whole_pdf": sc["p_token"],
                                           "region_page": b["region_page"], "target_pages": b["target_pages"]}
        # Controls: original text and wrong keys.
        res["original"] = score(src_text, src_sents, mode, encoder)
        res["wrong_key"] = [score(text, sentences, mode, encoder, key=wk) for wk in WRONG_KEYS]
    res["perplexity"] = conditional_perplexity(model, tok, PPL_PROMPT, " ".join(text.split()[:600]))
    res["perplexity_source"] = conditional_perplexity(model, tok, PPL_PROMPT, " ".join(src_text.split()[:600]))
    return res


def normals_control(cache) -> None:
    """Token-test false positives on Parth's unmarked 'normal' texts (cheap, adds negatives)."""
    if "_normals" in cache:
        return
    rows = [r["generated_text"] for r in _ensure_fixtures().development_rows() if r["condition"] == "normal"]
    tk = derive_subkeys(KEY)[1]
    cache["_normals"] = {"p_token": [token_p(t, tk) for t in rows]}


def cmd_evaluate(args) -> None:
    from semwm.encoders.sentence_encoder import SentenceEncoder
    from semwm.generation import load_lm

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "eval_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    encoder = SentenceEncoder(C.ENCODER_PATH, device="cpu")
    model, tok = load_lm(C.GENERATOR_PATH, device="cpu", threads=args.threads)
    for doc in doc_list():
        for mode in MODES:
            key = f"{doc.stem}/{mode}"
            if key in cache or not report_of(out_dir_for(args, doc, mode)):
                continue
            log(f"evaluate {key}")
            cache[key] = eval_output(args, doc, mode, encoder, model, tok)
            cache_path.write_text(json.dumps(cache, indent=1, default=str))
    normals_control(cache)
    cache_path.write_text(json.dumps(cache, indent=1, default=str))


# ------------------------------------------------------------------ report
def rate(vals, alpha=ALPHA):
    vals = [v for v in vals if v is not None]
    return (sum(v <= alpha for v in vals), len(vals)) if vals else (0, 0)


def fmt(hits_n) -> str:
    h, n = hits_n
    return f"{h}/{n} ({h / n:.0%})" if n else "n/a"


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def cmd_report(args) -> None:
    out = Path(args.out)
    cache = json.loads((out / "eval_cache.json").read_text())
    normals = cache.pop("_normals", None)
    by_mode = {m: [v for v in cache.values() if v["mode"] == m] for m in MODES}
    docs = sorted({v["doc"] for v in cache.values()})
    L = ["# Hybrid watermark measurement (CPU)", "",
         "Settings: Qwen2.5-0.5B-Instruct on CPU, 4 LSH bits, lambda 0.25, margin 0, token delta 2.0, gamma 0.5, "
         f"context width 4, alpha {ALPHA}. Sentence key = derived sub-key in token/both modes, raw key in sentence mode.", "",
         f"Documents evaluated ({len(docs)}): " + ", ".join(docs), ""]
    sents = {m: sum(v["sentences"] for v in by_mode[m]) for m in MODES}
    L += ["Sentences written per mode: " + ", ".join(f"{m} {sents[m]}" for m in MODES), ""]
    csv_rows = []

    def table(title, field, note):
        L.extend([f"## {title}", "", note, "", "| Attack | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)])
        for a in ATTACKS:
            row = []
            for m in MODES:
                r = rate([v["attacks"][a][field] for v in by_mode[m] if a in v["attacks"]])
                row.append(fmt(r))
                csv_rows.append({"table": field, "attack": a, "mode": m, "detected": r[0], "total": r[1]})
            L.append(f"| {a} | " + " | ".join(row) + " |")
        L.append("")

    table("Detection by the mode's own test (combined of the marks that mode carries)", "p_combined",
          "sentence mode = sentence test, token mode = token test, both = Bonferroni combination (2 x smaller p).")
    table("Detection by the token test alone", "p_token", "Whole-text calibrated detector (region search for the buried PDF).")
    table("Detection by the sentence test alone", "p_sentence", "Whole-document SemStamp test (for the buried PDF it covers all 30 pages).")
    table("Detection by combining both tests (any mode)", "p_combined_both_marks",
          "Shows what the combined check reports for each file regardless of which marks were written.")

    L += ["## False positives", "", "| Control | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
    for label, getter in (("Original (unwatermarked) text, own test", lambda v: [v["original"]["p_combined"]]),
                          ("Original text, token test", lambda v: [v["original"]["p_token"]]),
                          ("Original text, sentence test", lambda v: [v["original"]["p_sentence"]]),
                          ("Wrong key, own test (10 keys)", lambda v: [w["p_combined"] for w in v["wrong_key"]]),
                          ("Wrong key, combined of both marks (10 keys)", lambda v: [w["p_combined_both_marks"] for w in v["wrong_key"]])):
        row = [fmt(rate([p for v in by_mode[m] for p in getter(v)])) for m in MODES]
        L.append(f"| {label} | " + " | ".join(row) + " |")
    L += ["", "Entries are false positives out of tests run."]
    if normals:
        h, n = rate(normals["p_token"])
        L += ["", f"Extra token-test control: {h} of {n} unmarked texts from Parth's baseline set "
              f"(experiments/baseline_results.csv, condition 'normal') flagged at alpha {ALPHA}."]
    L.append("")

    L += ["## Quality and cost", "", "| Metric | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
    ppl = [f"{mean([v['perplexity'] for v in by_mode[m]]):.2f}" for m in MODES]
    L.append("| Mean perplexity of the output (scored by Qwen2.5-0.5B) | " + " | ".join(ppl) + " |")
    src = mean([v["perplexity_source"] for v in by_mode["sentence"]])
    L.append(f"| Mean perplexity of the source text (reference) | {src:.2f} | {src:.2f} | {src:.2f} |")
    cps = [f"{mean([v['generation'].get('attempts_per_accepted_sentence') for v in by_mode[m]]):.2f}" for m in MODES]
    L.append("| Mean candidates per sentence | " + " | ".join(cps) + " |")
    fb = [f"{mean([v['generation'].get('fallback_rate', 0) for v in by_mode[m]]):.1%}" for m in MODES]
    L.append("| Mean constrained fallback rate | " + " | ".join(fb) + " |")
    secs = [f"{sum(v['seconds'] for v in by_mode[m]) / max(1, sum(v['sentences'] for v in by_mode[m])):.1f}" for m in MODES]
    L.append("| Seconds per sentence | " + " | ".join(secs) + " |")
    L.append("")
    L += ["## Per document (combined p of the mode's own test, no attack)", "", "| Document | " + " | ".join(MODES) + " |",
          "|---|" + "---|" * len(MODES)]
    for d in docs:
        row = []
        for m in MODES:
            v = cache.get(f"{d}/{m}")
            p = v["attacks"]["none"]["p_combined"] if v else None
            row.append("n/a" if p is None else f"{p:.1e}")
        L.append(f"| {d} | " + " | ".join(row) + " |")
    L += ["", "## Caveats", ""] + [f"- {c}" for c in args.caveat]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with (out / "detection_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["table", "attack", "mode", "detected", "total"])
        w.writeheader()
        w.writerows(csv_rows)
    summary = {k: {kk: vv for kk, vv in v.items() if kk != "generation"} for k, v in cache.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    log(f"wrote {out / 'RESULTS.md'}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["generate", "evaluate", "report"])
    p.add_argument("--work", default=str(ROOT / "results/hybrid/work"))
    p.add_argument("--out", default=str(ROOT / "results/hybrid"))
    p.add_argument("--docs", nargs="*", help="document stems to include (default: all)")
    p.add_argument("--max-sentences", type=int, default=None, help="cap planned sentences per sweep document")
    p.add_argument("--rainwater-sentences", type=int, default=None, help="cap for the rainwater demo (default: all 54)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--caveat", action="append", default=[])
    args = p.parse_args()
    {"generate": cmd_generate, "evaluate": cmd_evaluate, "report": cmd_report}[args.stage](args)


if __name__ == "__main__":
    main()
