"""Score multiple document reconstructions with one shared null per document."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from calibrated import discrete_union_bound, green_count_pmf, upper_tails
from config import WatermarkConfig
from detect import WatermarkDetector
from watermark import context_seed, get_green_mask_np, green_list_size


def _typography(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(str.maketrans({
        "\r": "\n", "\u00ad": None, "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    }))


def candidate_texts(extract: dict[str, str]) -> dict[str, str]:
    """Generate a fixed set of candidates using only one document's extracts."""
    raw = extract["raw"]
    normalized = _typography(raw.replace("\r\n", "\n"))
    paragraphs = re.split(r"\n[ \t]*\n+", normalized)
    candidates = {
        "raw": raw,
        "reflow": "\n\n".join(" ".join(paragraph.split()) for paragraph in paragraphs),
        "flat": " ".join(normalized.split()),
    }
    if "layout" in extract:
        layout = extract["layout"]
        candidates["layout"] = layout
        candidates["layout_flat"] = " ".join(_typography(layout).split())
        joined_words = re.sub(r"([^\W\d_])-[ \t]*\n[ \t]*(?=[^\W\d_])", r"\1", normalized)
        candidates["dehyphenated"] = " ".join(joined_words.split())
    for name in ("opendataloader", "pymupdf4llm"):
        if name in extract:
            candidates[name] = extract[name]
    return candidates


def context_token_counts(token_ids, width: int) -> Counter:
    return Counter((tuple(token_ids[i - width:i]), token_ids[i]) for i in range(width, len(token_ids)))


def rank_minimum(pvalues: np.ndarray) -> float:
    """Rows are the observed key followed by shared null draws, columns are views."""
    best = pvalues.min(axis=1)
    return float(np.count_nonzero(best <= best[0]) / best.size)


def score_document_groups(
    groups: dict[str, dict[str, Counter]], vocab_size: int, cfg: WatermarkConfig,
    draws: int, rng: np.random.Generator,
) -> dict:
    """Each group is one hypothesis test for one available document representation.

    Equal evidence sets share a column. Each observed or simulated color is reused
    wherever the same context-token pair appears. Under the ideal random-mask null,
    the observed and simulated columns come from exchangeable keys.
    """
    if draws < 1 or vocab_size < 1:
        raise ValueError("draws and vocabulary size must be positive")
    views = {}
    memberships = defaultdict(lambda: defaultdict(list))
    context_sizes = []
    group_positions = {}
    for group, variants in groups.items():
        group_positions[group] = {}
        for name, counts in variants.items():
            events = frozenset(counts)
            if events not in views:
                column = len(views)
                views[events] = column
                sizes = Counter()
                # The Counter preserves the stable occurrence order of the text.
                for context, token in counts:
                    if not 0 <= token < vocab_size:
                        raise ValueError("a scored token is outside the vocabulary")
                    memberships[context][token].append(column)
                    sizes[context] += 1
                context_sizes.append(list(sizes.values()))
            group_positions[group][name] = views[events]

    green_size = green_list_size(vocab_size, cfg.green_fraction)
    hits = np.zeros((draws + 1, len(views)), dtype=np.int32)
    observed_green = set()
    for context, followers in memberships.items():
        seed = context_seed(context, cfg.secret_key, cfg.hash_mode)
        mask = get_green_mask_np(vocab_size, seed, cfg.green_fraction)
        remaining = np.full(draws, green_size, dtype=np.int32)
        for j, (token, columns) in enumerate(followers.items()):
            null_green = rng.integers(vocab_size - j, size=draws) < remaining
            remaining -= null_green
            hits[1:, columns] += null_green[:, None]
            if mask[token]:
                hits[0, columns] += 1
                observed_green.add((context, token))

    tails = [upper_tails(green_count_pmf([(1,) * size for size in sizes], vocab_size, green_size))
             for sizes in context_sizes]
    pvalues = np.column_stack([tail[hits[:, column]] for column, tail in enumerate(tails)])
    results = {}
    for group, positions in group_positions.items():
        selected = list(dict.fromkeys(positions.values()))
        observed = {name: float(pvalues[0, column]) for name, column in positions.items()}
        best = min(observed, key=observed.get)
        minimum = observed[best]
        raw_counts = groups[group]["raw"]
        results[group] = {
            "views_tested": len(selected),
            "best_view": best,
            "view_p_values": observed,
            "raw_full_green_tokens": sum(count for pair, count in raw_counts.items() if pair in observed_green),
            "raw_full_tokens": sum(raw_counts.values()),
            "uncorrected_minimum": minimum,
            "discrete_union": float(discrete_union_bound([tails[column] for column in selected], minimum)),
            "joint_randomization": rank_minimum(pvalues[:, selected]),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="raw UTF-8 document extract")
    parser.add_argument("--layout-file", type=Path, help="optional coordinate-ordered text extract")
    parser.add_argument("--draws", type=int, default=4095)
    parser.add_argument("--gamma", type=float, default=WatermarkConfig.green_fraction)
    parser.add_argument("--context-width", type=int, default=WatermarkConfig.context_width)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    cfg = WatermarkConfig(green_fraction=args.gamma, context_width=args.context_width)
    detector = WatermarkDetector.from_pretrained(wm_cfg=cfg)
    extract = {"raw": args.file.read_text(encoding="utf-8")}
    if args.layout_file is not None:
        extract["layout"] = args.layout_file.read_text(encoding="utf-8")
    counts = {name: context_token_counts(detector.tokenize(text), cfg.context_width)
              for name, text in candidate_texts(extract).items()}
    result = score_document_groups({"document": counts}, detector.vocab_size, cfg,
                                   args.draws, np.random.default_rng())["document"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
