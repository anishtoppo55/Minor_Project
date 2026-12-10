"""Stage A of the parameter sweep: collect candidate pools on a GPU.

For every fact (source sentence) of every document, sample many rewrites at
several temperatures with the same prompt the online generator uses, then store
each candidate with its filter reasons, its SemStamp-encoder embedding and its
similarity to the fact and to the paragraph. No key is involved: Stage B replays
SemStamp selection offline for any key and any settings.

    python -m semwm.rewrite.pools collect examples/sweep/* --out-dir pools/ --device cuda \\
        --schedule 0.7:64,0.9:128,1.1:64 --shard 0/2
    python -m semwm.rewrite.pools summary pools/

Per document <stem>:
    <stem>.pool.json   document blocks, facts, candidate records (text, block, fact, temperature, reasons, sims)
    <stem>.pool.npz    float16 embeddings: `cand` [n_candidates, dim] (zeros where text is empty), `facts` [n_facts, dim]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..common import config as C
from ..common.data_io import run_header
from .document_io import read_document
from .grounded import FactRewriter, candidate_reasons, extract, make_plan
from .verify import sha256_file


def parse_schedule(text: str) -> list[tuple[float, int]]:
    out = []
    for part in text.split(","):
        t, _, n = part.partition(":")
        out.append((float(t), int(n)))
    if not out or any(n < 1 for _, n in out):
        raise ValueError("schedule must look like 0.7:64,0.9:128")
    return out


def _unit(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


def collect_document(path: Path, out_dir: Path, rewriter: FactRewriter, encoder, eval_encoder,
                     schedule: list[tuple[float, int]], max_sentences_per_block: int = 12, log=print) -> dict:
    t0 = time.time()
    doc = read_document(path)
    prose = [b for b in doc.blocks if b.kind == "prose"]
    plan = make_plan([b.text for b in prose], max_sentences_per_block)
    records = []
    for j, facts in enumerate(plan.facts):
        paragraph = plan.sources[j]
        for f, fact in enumerate(facts):
            for temp, n in schedule:
                for raw in rewriter.sample(paragraph, fact, n, temp):
                    c = extract(raw)
                    reasons = (["incomplete"] if raw else ["empty"]) if not c else candidate_reasons(c, paragraph, fact)
                    records.append({"block": j, "fact": f, "temperature": temp, "text": c, "raw": raw[:400],
                                    "reasons": reasons})
        log(f"  {path.name}: paragraph {j + 1}/{len(plan.facts)} done, {len(records)} candidates, "
            f"{time.time() - t0:.0f}s")

    texts = sorted({r["text"] for r in records if r["text"]})
    index = {t: i for i, t in enumerate(texts)}
    emb_u = encoder.encode(texts) if texts else np.zeros((0, encoder.dimension), np.float32)
    ev_u = _unit(eval_encoder.encode(texts)) if texts else None
    fact_list = [fact for fs in plan.facts for fact in fs]
    fact_emb = encoder.encode(fact_list)
    fact_ev = _unit(eval_encoder.encode(fact_list))
    para_ev = _unit(eval_encoder.encode(plan.sources))
    fact_row = {(j, f): plan.offset[j] + f for j in range(len(plan.facts)) for f in range(len(plan.facts[j]))}

    cand = np.zeros((len(records), encoder.dimension), dtype=np.float16)
    for i, r in enumerate(records):
        if r["text"]:
            u = index[r["text"]]
            cand[i] = emb_u[u]
            r["sim_fact"] = round(float(ev_u[u] @ fact_ev[fact_row[(r["block"], r["fact"])]]), 4)
            r["sim_paragraph"] = round(float(ev_u[u] @ para_ev[r["block"]]), 4)
    stem = path.stem
    np.savez_compressed(out_dir / f"{stem}.pool.npz", cand=cand, facts=fact_emb.astype(np.float16))
    meta = {"file": path.name, "format": doc.fmt, "sha256": sha256_file(path),
            "blocks": [{"kind": b.kind, "text": b.text} for b in doc.blocks],
            "paragraphs": plan.sources, "facts": plan.facts, "schedule": schedule,
            "max_sentences_per_block": max_sentences_per_block, "encoder": encoder.info(),
            "eval_encoder": eval_encoder.info(), "seconds": time.time() - t0, "candidates": records}
    (out_dir / f"{stem}.pool.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    usable = sum(1 for r in records if r["text"] and not r["reasons"])
    log(f"{path.name}: {len(fact_list)} facts, {len(records)} candidates ({usable} pass the text filters), "
        f"{time.time() - t0:.0f}s")
    return {"file": path.name, "facts": len(fact_list), "candidates": len(records), "usable": usable,
            "seconds": time.time() - t0}


def load_pool(out_dir: Path, stem: str) -> tuple[dict, np.ndarray, np.ndarray]:
    meta = json.loads((out_dir / f"{stem}.pool.json").read_text(encoding="utf-8"))
    z = np.load(out_dir / f"{stem}.pool.npz")
    return meta, z["cand"].astype(np.float32), z["facts"].astype(np.float32)


def summary(out_dir: Path, keys: int = 20, min_similarity: float = 0.6) -> list[dict]:
    """Quick look: how many LSH regions can each fact reach (3 bits), and the filter mix."""
    from collections import Counter

    from ..common.config import SemStampConfig
    from ..semstamp import LSHPartition

    rows = []
    for jf in sorted(out_dir.glob("*.pool.json")):
        meta, cand, _ = load_pool(out_dir, jf.name[:-len(".pool.json")])
        recs = meta["candidates"]
        reasons = Counter(r["reasons"][0] if r["reasons"] else "ok" for r in recs)
        ok = np.array([bool(r["text"]) and not r["reasons"] and r.get("sim_fact", 0) >= min_similarity for r in recs])
        dissimilar = sum(1 for r in recs if r["text"] and not r["reasons"] and r.get("sim_fact", 0) < min_similarity)
        facts = sorted({(r["block"], r["fact"]) for r in recs})
        regions = {m: [] for m in (0.0, 0.01, 0.02)}
        for margin in regions:
            for k in range(keys):
                p = LSHPartition(cand.shape[1], SemStampConfig(secret_key=f"summary-{k}", margin=margin))
                st, mok = p.states(cand), p.margin_ok(cand)
                for fact in facts:
                    sel = ok & mok & np.array([(r["block"], r["fact"]) == fact for r in recs])
                    regions[margin].append(len(set(st[sel].tolist())))
        rows.append({"file": meta["file"], "facts": len(facts), "candidates": len(recs),
                     "pass_text_filters": int(sum(1 for r in recs if r["text"] and not r["reasons"])),
                     "dissimilar": dissimilar, "reasons": dict(reasons),
                     **{f"regions_per_fact@margin{m}": round(float(np.mean(v)), 2) for m, v in regions.items()}})
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m semwm.rewrite.pools", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("inputs", nargs="+")
    c.add_argument("--out-dir", default="pools")
    c.add_argument("--model", help="generation model folder")
    c.add_argument("--device", default="auto")
    c.add_argument("--schedule", default="0.7:64,0.9:128,1.1:64", help="temperature:count pairs")
    c.add_argument("--batch", type=int, default=64)
    c.add_argument("--shard", default="0/1", help="i/n: process every n-th document starting at i")
    s = sub.add_parser("summary")
    s.add_argument("out_dir")
    s.add_argument("--keys", type=int, default=20)
    args = p.parse_args(argv)

    if args.cmd == "summary":
        for row in summary(Path(args.out_dir), args.keys):
            print(json.dumps(row))
        return

    from ..encoders.sentence_encoder import SentenceEncoder
    from ..generation import load_lm

    i, n = (int(x) for x in args.shard.split("/"))
    inputs = sorted(Path(x) for x in args.inputs)[i::n]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model or C.GENERATOR_PATH
    model, tok = load_lm(model_path, device=args.device)
    encoder = SentenceEncoder(C.ENCODER_PATH, device=args.device)
    eval_encoder = SentenceEncoder(C.EVAL_ENCODER_PATH, device=args.device)
    rewriter = FactRewriter(model, tok, batch=args.batch)
    schedule = parse_schedule(args.schedule)
    print(f"shard {i}/{n}: {len(inputs)} documents, generator {Path(model_path).name} on "
          f"{next(model.parameters()).device}", flush=True)
    results = []
    for path in inputs:
        if (out_dir / f"{path.stem}.pool.npz").exists():
            print(f"{path.name}: already collected, skipping", flush=True)
            continue
        results.append(collect_document(path, out_dir, rewriter, encoder, eval_encoder, schedule,
                                        log=lambda m: print(m, flush=True)))
    (out_dir / f"manifest_shard{i}of{n}.json").write_text(json.dumps(run_header(
        generator=Path(model_path).name, schedule=schedule, shard=args.shard, documents=results), indent=2))


if __name__ == "__main__":
    main()
