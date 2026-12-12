"""Experiment driver (CPU).

    python -m semwm.evaluation.run_experiments generate  --num-prompts 20
    python -m semwm.evaluation.run_experiments transform --paraphrase-docs 10 --document-docs 8
    python -m semwm.evaluation.run_experiments detect
    python -m semwm.evaluation.run_experiments report

Stages read and write files under `data/` and `results/`, so each can be rerun
alone. Raw text goes to JSONL, tables to CSV. Secret keys are never written.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import pandas as pd

from ..attacks import ATTACKS, apply_attack
from ..common import config as C
from ..common.data_io import read_jsonl, run_header, write_json, write_jsonl
from ..common.text import join_sentences, split_sentences
from ..core import detect_sentences, generate_document
from ..documents import OCR_TRANSFORMS, TRANSFORMS, run_transform
from ..documents.pdf_ocr import available_engine
from ..encoders.sentence_encoder import SentenceEncoder
from ..evaluation.detection_metrics import robustness_retention, summarize_detection
from ..evaluation.latency_metrics import overhead_table, peak_rss_mb
from ..evaluation.quality_metrics import conditional_perplexity, repetition_rate, text_similarity
from ..ksemstamp import KMeansPartition, load_centers
from ..semstamp import LSHPartition

DATA, RESULTS = C.SEM_ROOT / "data", C.SEM_ROOT / "results"
SUFFIX = " Answer in a single plain paragraph of about ten complete sentences."
SEMSTAMP_KEY = "semstamp-study-key"      # study key; the official public constants are NOT used
KSEMSTAMP_KEY = "ksemstamp-study-key"
WRONG_KEY = "some-other-key"
SEMANTIC_METHODS = ("semstamp", "ksemstamp")


def load_prompts(n: int) -> list[str]:
    lines = [l.strip() for l in (C.REPO_ROOT / "prompts" / "prompts.txt").read_text().splitlines() if l.strip()]
    return lines[:n]


def build_partitions(encoder, ss_margin: float | None = None, ks_margin: float | None = None):
    ss_cfg = C.SemStampConfig(secret_key=SEMSTAMP_KEY, **({} if ss_margin is None else {"margin": ss_margin}))
    ks_cfg = C.KSemStampConfig(secret_key=KSEMSTAMP_KEY, **({} if ks_margin is None else {"margin": ks_margin}))
    centers = load_centers(C.OFFICIAL_C4_CENTROIDS)
    parts = {"semstamp": LSHPartition(encoder.dimension, ss_cfg),
             "ksemstamp": KMeansPartition(centers, ks_cfg)}
    wrong = LSHPartition(encoder.dimension, C.SemStampConfig(secret_key=WRONG_KEY))
    return parts, wrong, {"semstamp": ss_cfg, "ksemstamp": ks_cfg}


# ---------------------------------------------------------------------------
# Stage 1: generate
# ---------------------------------------------------------------------------
def _corpus_path(method: str) -> Path:
    return DATA / ("normal" if method == "normal" else "watermarked") / f"corpus_{method}.jsonl"


def _load_existing(method: str) -> list[dict]:
    path = _corpus_path(method)
    return read_jsonl(path) if path.exists() else []


def stage_generate(args) -> None:
    """Generate the corpora. With --resume, documents already on disk are kept and skipped,
    so a run cut off by a Kaggle session limit can be continued."""
    from ..generation import LMSentenceGenerator, load_lm
    from ..kgw import kgw_generate, make_kgw_config

    prompts = load_prompts(args.num_prompts)
    encoder = SentenceEncoder(C.ENCODER_PATH, device=args.device)
    parts, _, cfgs = build_partitions(encoder, args.semstamp_margin, args.ksemstamp_margin)
    model, tok = load_lm(C.GENERATOR_PATH, device=args.device)
    kgw_cfg = make_kgw_config(delta=args.kgw_delta, hash_mode=args.kgw_hash_mode)
    print(f"generator on {next(model.parameters()).device}, encoder on {encoder.device}", flush=True)

    methods = ("normal", "semstamp", "ksemstamp", "kgw")
    docs = {m: (_load_existing(m) if args.resume else []) for m in methods}
    gen_path = RESULTS / "tables" / "generation_records.csv"
    gen_rows: list[dict] = (pd.read_csv(gen_path).to_dict("records") if args.resume and gen_path.exists() else [])
    attempts_path = RESULTS / "logs" / "attempts.jsonl"
    attempts_log: list[dict] = read_jsonl(attempts_path) if args.resume and attempts_path.exists() else []
    done = {d["sample_id"] for m in methods for d in docs[m]}

    def checkpoint() -> None:
        for name, rows in docs.items():
            write_jsonl(_corpus_path(name), rows)
        write_jsonl(attempts_path, attempts_log)
        gen_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(gen_rows).to_csv(gen_path, index=False)

    for pid, base in enumerate(prompts):
        prompt = base + SUFFIX
        for s in range(args.seeds):
            seed = 1000 * s + pid
            for method in ("normal", "semstamp", "ksemstamp"):
                sid = f"{method}_{pid:03d}_{s}"
                if sid in done:
                    continue
                gen = LMSentenceGenerator(model, tok, prompt, max_new_tokens=args.candidate_tokens, seed=seed,
                                          temperature=args.temperature, top_p=args.top_p,
                                          repetition_penalty=args.repetition_penalty)
                part = parts.get(method)
                cfg = cfgs.get(method)
                res = generate_document(gen, encoder, part, args.sentences,
                                        max_trials=cfg.max_trials if cfg else 100,
                                        fallback=cfg.fallback if cfg else "accept",
                                        candidates_per_call=args.candidates_per_call)
                text = join_sentences(res.sentences)
                docs[method].append({"sample_id": sid, "prompt_id": pid, "seed": seed, "method": method,
                                     "watermarked": method != "normal", "prompt": base,
                                     "sentences": res.sentences, "text": text,
                                     "perplexity": conditional_perplexity(model, tok, prompt, text),
                                     "repetition_3gram": repetition_rate(text)})
                gen_rows.append({"sample_id": sid, "method": method, "prompt_id": pid, **res.summary()})
                attempts_log += [{"sample_id": sid, **a.__dict__} for a in res.attempts]
                print(f"[{sid}] {len(res.sentences)} sentences, {res.total_attempts} attempts, "
                      f"{res.seconds:.0f}s, fallbacks={res.fallback_count}", flush=True)
                checkpoint()
    # Token-level KGW documents (batched; same prompts and seeds).
    for s in range(args.seeds):
        todo = [pid for pid in range(len(prompts)) if f"kgw_{pid:03d}_{s}" not in done]
        if not todo:
            continue
        t0 = time.time()
        outs = kgw_generate(model, tok, [prompts[pid] + SUFFIX for pid in todo], kgw_cfg,
                            max_new_tokens=args.kgw_tokens, temperature=args.temperature, top_p=args.top_p,
                            seed=1000 * s)
        per_doc = (time.time() - t0) / len(todo)
        for pid, o in zip(todo, outs):
            sid = f"kgw_{pid:03d}_{s}"
            sents = split_sentences(o["text"])
            docs["kgw"].append({"sample_id": sid, "prompt_id": pid, "seed": 1000 * s, "method": "kgw",
                                "watermarked": True, "prompt": prompts[pid], "sentences": sents,
                                "text": o["text"],
                                "perplexity": conditional_perplexity(model, tok, prompts[pid] + SUFFIX, o["text"]),
                                "repetition_3gram": repetition_rate(o["text"])})
            gen_rows.append({"sample_id": sid, "method": "kgw", "prompt_id": pid, "sentence_count": len(sents),
                             "generation_seconds": per_doc})
        print(f"[kgw seed {s}] {len(todo)} documents in {time.time() - t0:.0f}s", flush=True)
    checkpoint()
    overhead_table(gen_rows).to_csv(RESULTS / "tables" / "generation_overhead.csv", index=False)
    write_json(DATA / "manifests" / "generation.json", run_header(
        num_prompts=len(prompts), seeds=args.seeds, sentences=args.sentences, candidates_per_call=args.candidates_per_call,
        candidate_tokens=args.candidate_tokens, temperature=args.temperature, top_p=args.top_p,
        repetition_penalty=args.repetition_penalty, generator=C.GENERATOR_PATH, encoder=encoder.info(),
        semstamp=cfgs["semstamp"].public_dict(), ksemstamp=cfgs["ksemstamp"].public_dict(),
        kgw=kgw_cfg.public_dict(), peak_rss_mb=peak_rss_mb()))


# ---------------------------------------------------------------------------
# Stage 2: transform (attacks and document conversions)
# ---------------------------------------------------------------------------
def load_corpus() -> list[dict]:
    docs = []
    for sub, names in (("normal", ["normal"]), ("watermarked", ["semstamp", "ksemstamp", "kgw"])):
        for n in names:
            docs += read_jsonl(DATA / sub / f"corpus_{n}.jsonl")
    return docs


TRANSFORM_PARTS = ("attacks", "paraphrase", "documents")


def _variants_path(part: str) -> Path:
    return DATA / "transformed" / f"variants_{part}.jsonl"


def stage_transform(args) -> None:
    """Each part writes its own file, so parts can run on different machines
    (for example paraphrase on a Kaggle GPU, documents locally with LibreOffice)."""
    docs = load_corpus()
    eval_enc = SentenceEncoder(C.EVAL_ENCODER_PATH, device=args.device)

    def make(doc, kind, name, text, sentences, tools="") -> dict:
        return {"sample_id": doc["sample_id"], "prompt_id": doc["prompt_id"], "method": doc["method"],
                "watermarked": doc["watermarked"], "variant": f"{kind}:{name}", "kind": kind,
                "name": name, "text": text, "sentences": sentences, "tools": tools,
                "similarity": text_similarity(eval_enc, doc["text"], text)}

    if "attacks" in args.parts:
        print("Structural and lexical attacks ...", flush=True)
        rows = []
        for doc in docs:
            for name in ATTACKS:
                if name == "none":
                    continue
                out = apply_attack(name, doc["sentences"], seed=doc["seed"] + 7)
                rows.append(make(doc, "attack", name, out.text, out.sentences))
        print(f"attacks: {write_jsonl(_variants_path('attacks'), rows)} variants", flush=True)

    if "paraphrase" in args.parts and args.paraphrase_docs:
        from ..attacks.paraphrase import LEVELS, LLMParaphraser
        from ..generation import load_lm

        model, tok = load_lm(C.GENERATOR_PATH, device=args.device)
        para = LLMParaphraser(model, tok, seed=11, batch_size=args.paraphrase_batch)
        pick = _subset(docs, args.paraphrase_docs)
        rows = []
        for level in LEVELS:
            t0 = time.time()
            texts = para.paraphrase([d["text"] for d in pick], level)
            rows += [make(d, "paraphrase", level, t, None, tools=f"llm:{Path(C.GENERATOR_PATH).name}")
                     for d, t in zip(pick, texts)]
            print(f"paraphrase {level}: {len(pick)} docs in {time.time() - t0:.0f}s", flush=True)
        write_jsonl(_variants_path("paraphrase"), rows)

    if "documents" in args.parts and args.document_docs:
        engine = available_engine()
        work_root = DATA / "transformed" / "work"
        rows = []
        for doc in _subset(docs, args.document_docs):
            work = work_root / doc["sample_id"]
            for tid in TRANSFORMS:
                if tid == "D0" or (tid in OCR_TRANSFORMS and engine is None):
                    continue
                try:
                    out = run_transform(tid, doc["text"], work)
                except Exception as exc:  # keep going; record the failure
                    print(f"  {doc['sample_id']} {tid} failed: {exc}", flush=True)
                    continue
                rows.append(make(doc, "document", tid, out.text, None, tools=out.tools))
            print(f"documents {doc['sample_id']} done", flush=True)
        shutil.rmtree(work_root, ignore_errors=True)
        write_jsonl(_variants_path("documents"), rows)


def _subset(docs: list[dict], per_method: int) -> list[dict]:
    out, seen = [], {}
    for d in docs:
        if seen.get(d["method"], 0) < per_method:
            out.append(d)
            seen[d["method"]] = seen.get(d["method"], 0) + 1
    return out


# ---------------------------------------------------------------------------
# Stage 3: detect
# ---------------------------------------------------------------------------
DETECTORS_FOR = {"normal": ("semstamp", "ksemstamp", "kgw"), "semstamp": ("semstamp", "semstamp_wrongkey"),
                 "ksemstamp": ("ksemstamp",), "kgw": ("kgw",)}


def stage_detect(args) -> None:
    from transformers import AutoConfig, AutoTokenizer

    from ..kgw import kgw_detect, make_kgw_config

    docs = load_corpus()
    variants = [v for part in TRANSFORM_PARTS if _variants_path(part).exists()
                for v in read_jsonl(_variants_path(part))]
    print(f"{len(docs)} documents, {len(variants)} variants", flush=True)
    encoder = SentenceEncoder(C.ENCODER_PATH, device=args.device)
    parts, wrong, _ = build_partitions(encoder)
    parts["semstamp_wrongkey"] = wrong
    tok = AutoTokenizer.from_pretrained(C.GENERATOR_PATH)
    vocab = AutoConfig.from_pretrained(C.GENERATOR_PATH).vocab_size
    gen_meta = read_jsonl_one(DATA / "manifests" / "generation.json")
    kgw_cfg = make_kgw_config(delta=gen_meta["kgw"]["delta"], hash_mode=gen_meta["kgw"]["hash_mode"])
    alpha = args.alpha

    def detect_all(sample: dict, kind: str, name: str, text: str, sentences, sim, tools="") -> list[dict]:
        rows = []
        for det in DETECTORS_FOR[sample["method"]]:
            if det == "kgw":
                rows.append(_row(sample, det, kind, name, "auto", kgw_detect(text, tok, vocab, kgw_cfg, alpha), sim, tools))
                continue
            boundaries = [("auto", split_sentences(text))]
            if sentences is not None:
                boundaries.append(("oracle", sentences))
            for boundary, sents in boundaries:
                rows.append(_row(sample, det, kind, name, boundary,
                                 detect_sentences(sents, encoder, parts[det], alpha), sim, tools))
        return rows

    records: list[dict] = []
    for d in docs:
        records += detect_all(d, "attack", "none", d["text"], d["sentences"], 1.0)
    for v in variants:
        if v["kind"] == "attack" and v["name"] == "none":
            continue  # already scored above from the original document
        records += detect_all(v, v["kind"], v["name"], v["text"], v["sentences"], v["similarity"], v["tools"])
    df = pd.DataFrame(records)
    df["attack"] = df["kind"] + ":" + df["name"]
    df.loc[(df.kind == "attack") & (df.name == "none"), "attack"] = "none"
    df.to_csv(RESULTS / "tables" / "detection_records.csv", index=False)
    print(f"{len(df)} detection records")


def read_jsonl_one(path):
    import json

    return json.loads(Path(path).read_text())


def _row(sample, detector, kind, name, boundary, r, sim, tools) -> dict:
    return {"sample_id": sample["sample_id"], "prompt_id": sample["prompt_id"], "generated_by": sample["method"],
            "detector": detector, "kind": kind, "name": name, "boundary": boundary,
            "watermarked": sample["method"] == detector, "z_score": r["z_score"], "p_value": r["p_value"],
            "detected": bool(r["detected"]), "evaluated": r.get("evaluated_transitions", r.get("tokens_evaluated")),
            "status": r["status"], "similarity": sim, "tools": tools}


# ---------------------------------------------------------------------------
# Stage 4: report
# ---------------------------------------------------------------------------
def stage_report(args) -> None:
    from .plots import make_all_plots

    df = pd.read_csv(RESULTS / "tables" / "detection_records.csv")
    df = df[df.detector != "semstamp_wrongkey"].copy() if not args.keep_wrongkey else df
    wk = pd.read_csv(RESULTS / "tables" / "detection_records.csv")
    wk = wk[wk.detector == "semstamp_wrongkey"]
    calib = {p for p in df.prompt_id.unique() if p % 2 == 0}
    summary = summarize_detection(df, calibration_prompts=calib)
    summary = robustness_retention(summary)
    summary.to_csv(RESULTS / "tables" / "detection_summary.csv", index=False)
    if len(wk):
        wk_rates = wk.groupby(["attack", "boundary"]).agg(n=("detected", "size"), false_detection_rate=("detected", "mean"),
                                                         mean_z=("z_score", "mean")).reset_index()
        wk_rates.to_csv(RESULTS / "tables" / "wrong_key_rates.csv", index=False)
    quality = pd.DataFrame(load_corpus())
    quality["words"] = quality.text.str.split().str.len()
    quality["sentence_count"] = quality.sentences.str.len()
    qcols = [c for c in ("perplexity", "repetition_3gram", "words", "sentence_count") if c in quality]
    qtable = quality.groupby("method")[qcols].agg(["mean", "median"]).round(3)
    qtable.to_csv(RESULTS / "tables" / "quality_by_method.csv")
    print("Quality by method (perplexity scored by the generation LM):\n" + qtable.to_string())
    make_all_plots(df, summary, RESULTS / "tables", RESULTS / "figures")
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 200):
        cols = ["detector", "attack", "boundary", "n_pos", "n_neg", "tpr", "fpr", "auc", "mean_z_pos", "retention"]
        print(summary[cols].round(3).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["generate", "transform", "detect", "report", "all"])
    p.add_argument("--num-prompts", type=int, default=20)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--sentences", type=int, default=10)
    p.add_argument("--candidates-per-call", type=int, default=8)
    p.add_argument("--candidate-tokens", type=int, default=64)
    p.add_argument("--kgw-delta", type=float, default=2.0)
    p.add_argument("--kgw-hash-mode", default="ordered")
    p.add_argument("--kgw-tokens", type=int, default=200)
    p.add_argument("--paraphrase-docs", type=int, default=0, help="documents per method to paraphrase (0 = skip)")
    p.add_argument("--document-docs", type=int, default=0, help="documents per method to convert (0 = skip)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.0, help="official SemStamp uses 1.05")
    p.add_argument("--resume", action="store_true", help="keep documents already generated and continue")
    p.add_argument("--parts", nargs="+", choices=TRANSFORM_PARTS, default=list(TRANSFORM_PARTS),
                   help="transform parts to run")
    p.add_argument("--paraphrase-batch", type=int, default=4)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--semstamp-margin", type=float, default=None, help="default 0.02 (official README)")
    p.add_argument("--ksemstamp-margin", type=float, default=None, help="default 0.02 (official README)")
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--keep-wrongkey", action="store_true")
    args = p.parse_args()
    for stage in (["generate", "transform", "detect", "report"] if args.stage == "all" else [args.stage]):
        print(f"##### {stage} #####", flush=True)
        {"generate": stage_generate, "transform": stage_transform, "detect": stage_detect, "report": stage_report}[stage](args)


if __name__ == "__main__":
    main()
