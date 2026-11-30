"""Run the conditional detector pilot on saved V0 text and synthetic nulls."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom, norm
from transformers import AutoTokenizer

from calibrated import count_weightings, detect_calibrated, discrete_union_bound, green_count_pmf, upper_tails
from config import EXPERIMENTS_DIR, WatermarkConfig
from detect import z_score
from watermark import green_list_size


def p_values(result: dict) -> dict[str, float]:
    scores = result["scores"]
    full, unique = scores["full"], scores["unique"]
    gamma = result["expected_ratio"]
    hits, count = full["weighted_green_count"], full["total_weight"]
    return {
        "v0_normal": float(norm.sf(z_score(hits, count, gamma))) if count else 1.0,
        "raw_binomial": float(binom.sf(hits - 1, count, gamma)),
        "dedup_binomial": float(binom.sf(unique["weighted_green_count"] - 1, unique["total_weight"], gamma)),
        "conditional_unique": unique["p_value"],
        "conditional_full": full["p_value"],
        "conditional_bonferroni": result["bonferroni_p_value"],
        "conditional_combined": result["p_value"],
    }


def summarize(pvalues: dict[str, np.ndarray], alphas: list[float]) -> dict:
    return {
        f"{alpha:.10g}": {name: int((p <= alpha).sum()) for name, p in pvalues.items()}
        for alpha in alphas
    }


def null_panel(draws: int, alphas: list[float]) -> dict:
    """Independent draws of uniform masks, conditional on three fixed token sequences."""
    rng = np.random.default_rng(42)
    vocab_size = 256
    gamma = 0.5
    green_size = green_list_size(vocab_size, gamma)
    width = 4
    fixtures = {
        "distinct_contexts": list(range(204)),
        "periodic_repeat": (list(range(8)) * 26)[:204],
        "shared_context_mixed_followers": [0, 1, 2, 3] + [
            token for block in range(40)
            for token in (5 if block < 25 else 6 + block % 6, 0, 1, 2, 3)
        ],
    }
    results = {}
    for name, tokens in fixtures.items():
        counts = defaultdict(Counter)
        for i in range(width, len(tokens)):
            counts[tuple(tokens[i - width:i])][tokens[i]] += 1
        weights = [tuple(followers.values()) for followers in counts.values()]
        green_labels = []
        for group in weights:
            labels = np.empty((draws, len(group)), dtype=bool)
            remaining_green = np.full(draws, green_size)
            for j in range(len(group)):
                labels[:, j] = rng.random(draws) < remaining_green / (vocab_size - j)
                remaining_green -= labels[:, j]
            green_labels.append(labels)

        trials, tails, observed, pvalues = {}, [], {}, {}
        for score, capped, scale in count_weightings(weights):
            if capped not in trials:
                hits = np.zeros(draws, dtype=np.int64)
                for group, labels in zip(capped, green_labels):
                    hits += labels @ np.asarray(group)
                tail = upper_tails(green_count_pmf(capped, vocab_size, green_size))
                trials[capped] = hits, tail[hits]
                tails.append(tail)
            hits, pvalues[score] = trials[capped]
            observed[score] = scale * hits

        n = len(tokens) - width
        distinct_pairs = sum(map(len, weights))
        full_hits = observed["full"]
        min_p = np.minimum.reduce(list(pvalues.values()))
        results[name] = {
            "n": draws,
            "scored_positions": n,
            "unique_context_token_pairs": distinct_pairs,
            "rejections": summarize({
                "v0_normal": norm.sf((full_hits - n * gamma) / np.sqrt(n * gamma * (1 - gamma))),
                "raw_binomial": binom.sf(full_hits - 1, n, gamma),
                "dedup_binomial": binom.sf(observed["unique"] - 1, distinct_pairs, gamma),
                "conditional_unique": pvalues["unique"],
                "conditional_full": pvalues["full"],
                "conditional_bonferroni": np.minimum(1, len(tails) * min_p),
                "conditional_combined": discrete_union_bound(tails, min_p),
            }, alphas),
        }
    return results


def saved_text_panel(alphas: list[float], local_files_only: bool) -> dict:
    results = {}
    for name in ("baseline", "delta"):
        meta = json.loads((EXPERIMENTS_DIR / f"{name}_metadata.json").read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(
            meta["model"], revision=meta["model_revision"], local_files_only=local_files_only
        )
        # The repository documents this placeholder as the key used in the saved runs.
        cfg = WatermarkConfig(secret_key="CHANGE_THIS_KEY", **meta["watermark"])
        records = defaultdict(list)
        # The committed V0 texts have LF line endings, including inside quoted
        # CSV fields. Restore them on checkouts with Git's CRLF conversion.
        with (EXPERIMENTS_DIR / f"{name}_results.csv").open(encoding="utf-8") as rows:
            for row in csv.DictReader(rows):
                ids = tokenizer(row["generated_text"], add_special_tokens=False)["input_ids"]
                result = detect_calibrated(ids, meta["vocab_size"], cfg)
                if (result["tokens_evaluated"] != int(row["tokens_evaluated"])
                        or result["scores"]["full"]["weighted_green_count"] != int(row["green_tokens"])):
                    raise ValueError(f"{name} sample {row['sample_id']} does not reproduce saved V0 counts")
                records[row["condition"]].append(result)
                if name == "baseline":
                    # Repeated block stress check. This remains paired with the original text.
                    repeated = detect_calibrated(ids * 4, meta["vocab_size"], cfg)
                    records[f"{row['condition']} ×4 block copy"].append(repeated)
        results[name] = {
            condition: {
                "n": len(group),
                "documents_with_repeats": sum(
                    result["tokens_evaluated"] > result["unique_context_token_pairs"] for result in group
                ),
                "rejections": summarize({
                    method: np.asarray(values)
                    for method, values in _columns(group).items()
                }, alphas),
            }
            for condition, group in records.items()
        }
    return results


def _columns(results: list[dict]) -> dict[str, list[float]]:
    columns = defaultdict(list)
    for result in results:
        for method, p_value in p_values(result).items():
            columns[method].append(p_value)
    return columns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=100_000)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be at least one")
    alphas = [0.01, 0.001, float(norm.sf(4.0))]
    result = {
        "alphas": alphas,
        "synthetic_null": null_panel(args.draws, alphas),
        "saved_text": saved_text_panel(alphas, args.local_files_only),
    }
    report = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
