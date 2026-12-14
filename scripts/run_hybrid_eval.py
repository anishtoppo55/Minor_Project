"""Measure the hybrid (token + sentence) watermark, on CPU or GPU, with repetitions.

    python scripts/run_hybrid_eval.py generate --max-sentences 54      # slow, resumable
    python scripts/run_hybrid_eval.py evaluate                         # attacks + detection, resumable
    python scripts/run_hybrid_eval.py report                           # writes results/hybrid/RESULTS.md

GPU, repeated, split over two GPUs (one process per GPU, see kaggle/semwm_eval_kaggle.ipynb):

    CUDA_VISIBLE_DEVICES=0 python scripts/run_hybrid_eval.py generate --device cuda --reps 5 --shard 0/2 ...
    CUDA_VISIBLE_DEVICES=1 python scripts/run_hybrid_eval.py generate --device cuda --reps 5 --shard 1/2 ...

Every (repetition, document, mode) triple is written once with the real generator (modes: sentence,
token, both). Repetition 0 uses the fixed KEY and seed 0 (the original CPU layout); repetition r > 0
uses a fresh key `KEY-repNN`, generator seed r, other attack seeds and another burying position. Finished
outputs are found again from `<work>[/repNN]/<doc>/<mode>/*.report.json`, so the job can be killed and
restarted. `evaluate` caches per-output results in `<out>/eval_cache[.shardIofN].json`; `report` merges
every cache file in `<out>`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import os
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semwm.common import config as C  # noqa: E402
from semwm.common.config import SemStampConfig  # noqa: E402
from semwm.evaluation import multirun as MR  # noqa: E402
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


def key_for(rep: int) -> str:
    """Repetition 0 keeps the original key; later repetitions get independent keys."""
    return KEY if rep == 0 else f"{KEY}-rep{rep:02d}"


def parse_shard(text: str) -> tuple[int, int]:
    i, _, n = text.partition("/")
    i, n = int(i), int(n or 1)
    if not 0 <= i < n:
        raise SystemExit(f"--shard must look like I/N with 0 <= I < N, got {text!r}")
    return i, n


def resolve_model(name: str | None) -> str:
    """A local path, a folder name under models/, or the configured default."""
    if not name:
        return C.GENERATOR_PATH
    if Path(name).exists():
        return str(name)
    local = C.MODELS_DIR / name.split("/")[-1]
    return str(local) if local.exists() else name


def units(args) -> list[tuple[int, Path]]:
    """(repetition, document) pairs that belong to this shard."""
    i, n = parse_shard(args.shard)
    docs = [d for d in doc_list() if not args.docs or d.stem in args.docs]
    allu = [(r, d) for r in range(args.reps) for d in docs]
    return [u for k, u in enumerate(allu) if k % n == i]


def cache_name(args) -> str:
    i, n = parse_shard(args.shard)
    return "eval_cache.json" if n == 1 else f"eval_cache.shard{i}of{n}.json"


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
    tmp_out = work / f".{doc.stem}.{os.getpid()}.tmp"
    prose = [b.text for b in read_document(doc).blocks if b.kind == "prose"]
    keep = len(prose)
    if max_sentences is not None:
        # Whole paragraphs only: the largest prefix within the cap, or the shortest prefix with at
        # least 10 sentences when the first paragraphs are short of that.
        fits = [k for k in range(1, len(prose) + 1) if make_plan(prose[:k], 12).total <= max_sentences]
        keep = fits[-1] if fits and make_plan(prose[:fits[-1]], 12).total >= 10 else next(
            (k for k in range(1, len(prose) + 1) if make_plan(prose[:k], 12).total >= 10), len(prose))
    tmp_out.write_text("\n\n".join(prose[:keep]) + "\n", encoding="utf-8")
    tmp_out.replace(out)  # atomic: shards may race to create the same file
    return out


def out_dir_for(args, doc: Path, mode: str, rep: int = 0) -> Path:
    base = Path(args.work) if rep == 0 else Path(args.work) / f"rep{rep:02d}"
    return base / doc.stem / mode


def cache_key(doc: Path, mode: str, rep: int) -> str:
    return f"{doc.stem}/{mode}" if rep == 0 else f"{doc.stem}/{mode}/r{rep}"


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

    todo = units(args)
    model, tok = load_lm(resolve_model(args.model), device=args.device, threads=args.threads)
    encoder = SentenceEncoder(C.ENCODER_PATH, device=args.device)
    eval_encoder = SentenceEncoder(C.EVAL_ENCODER_PATH, device=args.device)
    seed = 0

    def make_generator(plan, token_cfg=None):
        return GroundedGenerator(model, tok, plan, eval_encoder=eval_encoder, min_similarity=0.6,
                                 temperature=0.9, seed=seed, token_cfg=token_cfg)

    for rep, doc in todo:
        seed = rep
        src = truncated_input(doc, Path(args.work) / "_inputs", args.max_sentences if doc.stem != "rainwater_harvesting"
                              else args.rainwater_sentences)
        for mode in MODES:
            d = out_dir_for(args, doc, mode, rep)
            tag = cache_key(doc, mode, rep)
            if report_of(d):
                log(f"skip {tag} (done)")
                continue
            cfg = RewriteConfig(n_bits=N_BITS, lmbd=LMBD, margin=MARGIN, mode=mode, token_delta=DELTA,
                                token_gamma=GAMMA, token_context_width=CW, alpha=ALPHA, write_pdf=True)
            log(f"start {tag}")
            watermark_file(src, d, key_for(rep), make_generator=make_generator, encoder=encoder, eval_encoder=eval_encoder,
                           cfg=cfg, log=lambda m: log("  " + m))
            log(f"done {tag}")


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


def attack_variants(text_sentences, pdf_path, tmp: Path, seed: int = 1) -> dict[str, tuple[str, list[str]]]:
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
        a = apply_attack(name, text_sentences, seed=seed)
        out[name] = (a.text, a.sentences if a.sentences is not None else scorable_sentences(a.text))
    fx = _ensure_fixtures()
    for family in ("reword", "shorten", "reorder"):
        edited, _ = fx.apply_edit(base_text, family, seed)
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


def eval_output(args, doc: Path, mode: str, encoder, model, tok, rep: int = 0) -> dict:
    from semwm.documents.pdf_extract import pdf_to_text
    from semwm.evaluation.quality_metrics import conditional_perplexity
    from semwm.rewrite.chain import chain_sentences, scorable_sentences
    from semwm.rewrite.document_io import read_document

    d = out_dir_for(args, doc, mode, rep)
    key = key_for(rep)
    rep_json = json.loads(report_of(d).read_text(encoding="utf-8"))
    stem = report_of(d).name.replace(".report.json", "")
    docx, pdf = d / f"{stem}.docx", d / f"{stem}.pdf"
    saved = read_document(docx)
    sentences = chain_sentences(saved.blocks)
    text = "\n\n".join(b.text for b in saved.blocks if b.text.strip())
    src_text = (Path(args.work) / "_inputs" / f"{doc.stem}.txt").read_text(encoding="utf-8")
    src_sents = scorable_sentences(src_text)
    res = {"doc": doc.stem, "mode": mode, "rep": rep, "model": Path(resolve_model(args.model)).name,
           "sentences": rep_json["generation"].get("sentence_count", len(sentences)),
           "generation": rep_json["generation"], "seconds": rep_json["seconds"], "attacks": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, (t, s) in attack_variants(sentences, pdf, tmp, seed=1 + rep).items():
            res["attacks"][name] = score(t, s, mode, encoder, key=key)
        tk = derive_subkeys(key)[1]
        b = bury(text, tk, tmp, slot=10 + (rep * 7) % 9)
        whole = pdf_to_text(b["pdf"])
        sc = score(whole, scorable_sentences(whole), mode, encoder, key=key)
        # token p of the buried passage: Parth's page/window search (Bonferroni inside the scanner);
        # the sentence mark has no region search, so it is the whole-PDF test (diluted by the 29 other pages).
        pt, ps = b["region_p"], sc["p_sentence"]
        applicable = {"sentence": (None, ps), "token": (pt, None), "both": (pt, ps)}[mode]
        res["attacks"]["bury_30_pages"] = {"p_token": pt, "p_sentence": ps, "p_combined": combine(*applicable),
                                           "p_combined_both_marks": combine(pt, ps), "p_token_whole_pdf": sc["p_token"],
                                           "region_page": b["region_page"], "target_pages": b["target_pages"]}
        # Controls: original text and wrong keys.
        res["original"] = score(src_text, src_sents, mode, encoder, key=key)
        res["wrong_key"] = [score(text, sentences, mode, encoder, key=wk) for wk in WRONG_KEYS]
    res["perplexity"] = conditional_perplexity(model, tok, PPL_PROMPT, " ".join(text.split()[:600]))
    res["perplexity_source"] = conditional_perplexity(model, tok, PPL_PROMPT, " ".join(src_text.split()[:600]))
    return res


def normals_control(cache, rep: int = 0) -> None:
    """Token-test false positives on Parth's unmarked 'normal' texts (cheap, adds negatives)."""
    name = "_normals" if rep == 0 else f"_normals_r{rep}"
    if name in cache:
        return
    rows = [r["generated_text"] for r in _ensure_fixtures().development_rows() if r["condition"] == "normal"]
    tk = derive_subkeys(key_for(rep))[1]
    cache[name] = {"p_token": [token_p(t, tk) for t in rows]}


def cmd_evaluate(args) -> None:
    from semwm.encoders.sentence_encoder import SentenceEncoder
    from semwm.generation import load_lm

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / cache_name(args)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    encoder = SentenceEncoder(C.ENCODER_PATH, device=args.device)
    model, tok = load_lm(resolve_model(args.model), device=args.device, threads=args.threads)
    for rep, doc in units(args):
        for mode in MODES:
            key = cache_key(doc, mode, rep)
            if key in cache or not report_of(out_dir_for(args, doc, mode, rep)):
                continue
            log(f"evaluate {key}")
            cache[key] = eval_output(args, doc, mode, encoder, model, tok, rep)
            cache_path.write_text(json.dumps(cache, indent=1, default=str))
        normals_control(cache, rep)
        cache_path.write_text(json.dumps(cache, indent=1, default=str))


def load_caches(out: Path) -> dict:
    """Merge eval_cache.json and every eval_cache.shard*.json under `out`."""
    merged: dict = {}
    for path in sorted(out.glob("eval_cache*.json")):
        merged.update(json.loads(path.read_text()))
    return merged


# ------------------------------------------------------------------ report
def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def negatives_of(rows, field):
    """(p, document) of every negative control of the given rows: original text and wrong keys."""
    out = []
    for v in rows:
        out.append((v["original"][field], v["doc"]))
        out.extend((w[field], v["doc"]) for w in v["wrong_key"])
    return out


def cmd_report(args) -> None:
    out = Path(args.out)
    cache = load_caches(out)
    normals = [p for k in sorted(cache) if k.startswith("_normals") for p in cache[k]["p_token"]]
    cache = {k: v for k, v in cache.items() if not k.startswith("_normals")}
    by_mode = {m: [v for v in cache.values() if v["mode"] == m] for m in MODES}
    docs = sorted({v["doc"] for v in cache.values()})
    reps = sorted({v.get("rep", 0) for v in cache.values()})
    model = next((v["model"] for v in cache.values() if v.get("model")), "Qwen2.5-0.5B-Instruct")
    n_boot = args.bootstrap
    L = ["# Hybrid watermark measurement", "",
         f"Settings: {model}, 4 LSH bits, lambda 0.25, margin 0, token delta 2.0, gamma 0.5, "
         f"context width 4, alpha {ALPHA}. Sentence key = derived sub-key in token/both modes, raw key in sentence mode.", "",
         f"Documents ({len(docs)}): " + ", ".join(docs), "",
         f"Repetitions: {len(reps)} (each with its own key, generator seed and attack seeds; repetition 0 uses the base key). "
         f"Outputs per mode: " + ", ".join(f"{m} {len(by_mode[m])}" for m in MODES) + ".", ""]
    sents = {m: sum(v["sentences"] for v in by_mode[m]) for m in MODES}
    L += ["Sentences written per mode: " + ", ".join(f"{m} {sents[m]}" for m in MODES), "",
          "## How to read the tables", "",
          "- A cell is `rate (hits/n) [low, high]`. The interval is a 95% bootstrap over whole documents (rows of one "
          "document share text and are not independent). With fewer than 3 documents it falls back to a Wilson interval, "
          "which treats rows as independent and is too narrow.",
          f"- A hit means p <= alpha = {ALPHA} (nominal threshold). The false-positive table shows whether that threshold "
          "holds on negatives; the calibrated table sets the threshold from the negatives instead.",
          "- Negatives are the unwatermarked source text and the watermarked text tested with 10 wrong keys, per output.", ""]
    csv_rows = []
    metrics: dict = {"alpha": ALPHA, "n_boot": n_boot, "documents": docs, "repetitions": len(reps), "detection": {},
                     "false_positive": {}, "calibrated": {}}

    def table(title, field, note):
        L.extend([f"## {title}", "", note, "", "| Attack | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)])
        for a in ATTACKS:
            row = []
            for m in MODES:
                rows = [v for v in by_mode[m] if a in v["attacks"]]
                d = MR.detection_rate([v["attacks"][a][field] for v in rows], [v["doc"] for v in rows], ALPHA, n_boot)
                row.append(MR.fmt_rate(d))
                csv_rows.append({"table": field, "attack": a, "mode": m, "detected": d["hits"], "total": d["n"],
                                 "rate": d["rate"], "wilson_low": d["wilson_low"], "wilson_high": d["wilson_high"],
                                 "boot_low": d["boot_low"], "boot_high": d["boot_high"], "documents": d["n_groups"]})
                metrics["detection"].setdefault(field, {}).setdefault(a, {})[m] = d
            L.append(f"| {a} | " + " | ".join(row) + " |")
        L.append("")

    table("Detection by the mode's own test (combined of the marks that mode carries)", "p_combined",
          "sentence mode = sentence test, token mode = token test, both = Bonferroni combination (2 x smaller p).")
    table("Detection by the token test alone", "p_token", "Whole-text calibrated detector (region search for the buried PDF).")
    table("Detection by the sentence test alone", "p_sentence", "Whole-document SemStamp test (for the buried PDF it covers all 30 pages).")
    table("Detection by combining both tests (any mode)", "p_combined_both_marks",
          "Shows what the combined check reports for each file regardless of which marks were written.")

    L += ["## False positives at the nominal alpha", "",
          f"Expected rate if the tests are valid: at most {ALPHA:.0%}. A rate clearly above that means the p-values are too optimistic.", "",
          "| Control | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
    controls = (("Original (unwatermarked) text, own test", "p_combined", False),
                ("Original text, token test", "p_token", False),
                ("Original text, sentence test", "p_sentence", False),
                ("Wrong key, own test (10 keys)", "p_combined", True),
                ("Wrong key, combined of both marks (10 keys)", "p_combined_both_marks", True))
    for label, field, wrong in controls:
        row = []
        for m in MODES:
            pairs = [(w[field], v["doc"]) for v in by_mode[m] for w in (v["wrong_key"] if wrong else [v["original"]])]
            d = MR.detection_rate([p for p, _ in pairs], [g for _, g in pairs], ALPHA, n_boot)
            row.append(MR.fmt_rate(d))
            metrics["false_positive"].setdefault(label, {})[m] = d
            csv_rows.append({"table": "false_positive", "attack": label, "mode": m, "detected": d["hits"], "total": d["n"],
                             "rate": d["rate"], "wilson_low": d["wilson_low"], "wilson_high": d["wilson_high"],
                             "boot_low": d["boot_low"], "boot_high": d["boot_high"], "documents": d["n_groups"]})
        L.append(f"| {label} | " + " | ".join(row) + " |")
    if normals:
        d = MR.detection_rate(normals, list(range(len(normals))), ALPHA, n_boot)
        metrics["false_positive"]["Parth normal texts, token test"] = d
        L += ["", f"Extra token-test control: {d['hits']} of {d['n']} unmarked texts from Parth's baseline set "
              f"(experiments/baseline_results.csv, condition 'normal', one scoring per repetition) flagged at alpha {ALPHA}; "
              f"Wilson 95% [{MR.pct(d['wilson_low'])}, {MR.pct(d['wilson_high'])}]."]
    L.append("")

    L += ["## Calibrated detection (threshold set from the negatives)", "",
          "Score = -log10(p). The threshold is the empirical quantile of the negative scores (original text and wrong keys of the "
          "same mode), so the false-positive rate is fixed by construction. AUC is the chance that a watermarked output "
          "scores above a negative. A target FPR below 1/negatives cannot be resolved and is marked `*` (threshold = highest "
          "negative; read it as FPR 0 on this sample).", "",
          "| Attack | Mode | AUC | TPR @ 5% FPR | TPR @ 1% FPR | Positives | Negatives |", "|---|---|---|---|---|---|---|"]
    for a in ATTACKS:
        for m in MODES:
            rows = [v for v in by_mode[m] if a in v["attacks"]]
            pos = [v["attacks"][a]["p_combined"] for v in rows]
            neg = [p for p, _ in negatives_of(by_mode[m], "p_combined")]
            sep = MR.separation(pos, neg)
            metrics["calibrated"].setdefault(a, {})[m] = sep
            cells = []
            for f in (0.05, 0.01):
                e = sep["at_fpr"][f]
                cells.append("n/a" if e["tpr"] != e["tpr"] else f"{e['tpr']:.0%}" + ("" if e["resolvable"] else "*"))
            auc = "n/a" if sep["auc"] != sep["auc"] else f"{sep['auc']:.3f}"
            L.append(f"| {a} | {m} | {auc} | {cells[0]} | {cells[1]} | {sep['n_pos']} | {sep['n_neg']} |")
    L.append("")

    L += ["## Quality and cost", "", "| Metric | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
    ppl = [f"{mean([v['perplexity'] for v in by_mode[m]]):.2f}" for m in MODES]
    L.append(f"| Mean perplexity of the output (scored by {model}) | " + " | ".join(ppl) + " |")
    src = mean([v["perplexity_source"] for v in by_mode["sentence"]])
    L.append(f"| Mean perplexity of the source text (reference) | {src:.2f} | {src:.2f} | {src:.2f} |")
    cps = [f"{mean([v['generation'].get('attempts_per_accepted_sentence') for v in by_mode[m]]):.2f}" for m in MODES]
    L.append("| Mean candidates per sentence | " + " | ".join(cps) + " |")
    fb = [f"{mean([v['generation'].get('fallback_rate', 0) for v in by_mode[m]]):.1%}" for m in MODES]
    L.append("| Mean constrained fallback rate | " + " | ".join(fb) + " |")
    secs = [f"{sum(v['seconds'] for v in by_mode[m]) / max(1, sum(v['sentences'] for v in by_mode[m])):.1f}" for m in MODES]
    L.append("| Seconds per sentence | " + " | ".join(secs) + " |")
    L.append("")
    L += ["## Per document (median combined p of the mode's own test across repetitions, no attack)", "",
          "| Document | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
    for d in docs:
        row = []
        for m in MODES:
            ps = sorted(v["attacks"]["none"]["p_combined"] for v in by_mode[m]
                        if v["doc"] == d and v["attacks"]["none"]["p_combined"] is not None)
            row.append("n/a" if not ps else f"{ps[len(ps) // 2]:.1e} (n={len(ps)})")
        L.append(f"| {d} | " + " | ".join(row) + " |")
    L += ["", "## Caveats", ""] + [f"- {c}" for c in args.caveat]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with (out / "detection_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]), restval="")
        w.writeheader()
        w.writerows(csv_rows)
    summary = {k: {kk: vv for kk, vv in v.items() if kk != "generation"} for k, v in cache.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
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
    p.add_argument("--device", default="cpu", help="cpu, cuda or auto (use CUDA_VISIBLE_DEVICES to pick the GPU)")
    p.add_argument("--model", default=None, help="generator: path or folder name under models/ (default WATERMARK_MODEL)")
    p.add_argument("--reps", type=int, default=1, help="repetitions per document, each with a new key and seeds")
    p.add_argument("--shard", default="0/1", help="I/N: process only every N-th (repetition, document) unit, starting at I")
    p.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples for the report intervals")
    p.add_argument("--caveat", action="append", default=[])
    args = p.parse_args()
    {"generate": cmd_generate, "evaluate": cmd_evaluate, "report": cmd_report}[args.stage](args)


if __name__ == "__main__":
    main()
