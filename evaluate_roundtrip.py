"""Evaluate fixed text reconstructions and document-level watermark tests."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from config import EXPERIMENTS_DIR, WatermarkConfig
from roundtrip_detect import candidate_texts, context_token_counts, score_document_groups

ALPHAS = (0.01, 0.001)


def method_p_values(result: dict) -> dict:
    views = result["view_p_values"]
    return {
        "raw": views["raw"],
        "fixed_reflow": views.get("reflow", views["raw"]),
        "fixed_layout": views.get("layout", views["raw"]),
        "uncorrected_minimum": result["uncorrected_minimum"],
        "discrete_union": result["discrete_union"],
        "joint_randomization": result["joint_randomization"],
        **{name: views[name] for name in ("opendataloader", "pymupdf4llm") if name in views},
    }


def paired_gain(samples, alpha: float, comparator: str) -> dict:
    by_prompt = defaultdict(list)
    for sample in samples:
        p = method_p_values(sample["scores"])
        change = int(p["joint_randomization"] <= alpha) - int(p[comparator] <= alpha)
        by_prompt[sample["prompt_id"]].append(change)
    groups = list(by_prompt.values())
    changes = [change for group in groups for change in group]
    rng = np.random.default_rng(913)
    picked = rng.integers(len(groups), size=(5000, len(groups)))
    totals = np.asarray([sum(group) for group in groups])
    sizes = np.asarray([len(group) for group in groups])
    change_rates = totals[picked].sum(axis=1) / sizes[picked].sum(axis=1)
    return {
        "gains": changes.count(1), "losses": changes.count(-1),
        "difference": sum(changes) / len(changes),
        "prompt_bootstrap_95": np.quantile(change_rates, [0.025, 0.975]).tolist(),
    }


def summarize(samples: list[dict]) -> dict:
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["format"], sample["condition"]].append(sample)
    summary = defaultdict(dict)
    for (format_name, condition), group in groups.items():
        tests = {}
        for alpha in ALPHAS:
            hits = Counter()
            for sample in group:
                for method, p_value in method_p_values(sample["scores"]).items():
                    hits[method] += int(p_value <= alpha)
            tests[str(alpha)] = {
                "detections": dict(hits),
                "joint_gain_over_raw": paired_gain(group, alpha, "raw"),
                "joint_gain_over_layout": paired_gain(group, alpha, "fixed_layout"),
            }
            for parser in ("opendataloader", "pymupdf4llm"):
                if parser in hits:
                    tests[str(alpha)][f"joint_gain_over_{parser}"] = paired_gain(group, alpha, parser)
        summary[format_name][condition] = {
            "n": len(group),
            "mean_views_tested": float(np.mean([s["scores"]["views_tested"] for s in group])),
            "mean_original_pairs_retained": {
                view: float(np.mean([sample["retention"][view] for sample in group]))
                for view in group[0]["retention"]
            },
            "best_view_counts": dict(Counter(s["scores"]["best_view"] for s in group)),
            "tests": tests,
        }
    return dict(summary)


def evaluate(fixtures: dict, draws: int, local_files_only: bool) -> dict:
    meta = json.loads((EXPERIMENTS_DIR / "baseline_metadata.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(meta["model"], revision=meta["model_revision"],
                                               local_files_only=local_files_only)
    cfg = WatermarkConfig(secret_key="CHANGE_THIS_KEY", **meta["watermark"])
    samples = []
    for index, record in enumerate(fixtures["records"], 1):
        groups = {}
        for name, extract in record["extracts"].items():
            candidates = {"raw": extract["raw"]} if name == "original" else candidate_texts(extract)
            groups[name] = {
                variant: context_token_counts(tokenizer(text, add_special_tokens=False)["input_ids"], cfg.context_width)
                for variant, text in candidates.items()
            }
        rng = np.random.default_rng([20261128, record["sample_id"]])
        results = score_document_groups(groups, meta["vocab_size"], cfg, draws, rng)
        original_scores = results["original"]
        if (original_scores["raw_full_tokens"] != record["original_tokens_evaluated"]
                or original_scores["raw_full_green_tokens"] != record["original_green_tokens"]):
            raise ValueError(f"sample {record['sample_id']} does not reproduce the saved V0 counts")

        original = groups["original"]["raw"].keys()
        for name, scores in results.items():
            retention = {variant: len(original & counts.keys()) / len(original) if original else 1.0
                         for variant, counts in groups[name].items()}
            samples.append({"format": name, "sample_id": record["sample_id"], "prompt_id": record["prompt_id"],
                            "condition": record["condition"], "retention": retention, "scores": scores})
        if index % 25 == 0:
            print(f"Scored {index}/{len(fixtures['records'])} source documents", flush=True)
    return {"model": meta["model"], "model_revision": meta["model_revision"],
            "dpi": fixtures["dpi"], "font": fixtures["font"], "draws_per_document": draws,
            **({"upstream_parsers": fixtures["upstream_parsers"]} if "upstream_parsers" in fixtures else {}),
            "alpha": list(ALPHAS), "summary": summarize(samples), "samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=4095)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--formats", nargs="+", choices=("docx", "pdf_single", "pdf_columns", "ocr_columns"),
                        help="only score these formats and the original reference")
    args = parser.parse_args()
    if args.draws < 999:
        parser.error("use at least 999 draws to resolve the 0.001 cutoff")
    fixtures = json.loads(args.fixtures.read_text(encoding="utf-8"))
    if args.formats:
        formats = {"original", *args.formats}
        for record in fixtures["records"]:
            record["extracts"] = {name: values for name, values in record["extracts"].items() if name in formats}
    result = evaluate(fixtures, args.draws, args.local_files_only)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {len(result['samples'])} document results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
