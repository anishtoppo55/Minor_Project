"""Score the released SemStamp C4 data and a paired OCR boundary experiment."""

import argparse
from difflib import SequenceMatcher
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import subprocess
import sys

FIXTURE = "c4-semstamp-pegasus-parrot/semstamp-pegasus-bigram=False"
ENCODER_REVISION = "a77dce8530e100ac1101981e4be390546c1cb282"
LSH_BITS = 3
GREEN_FRACTION = 0.25
PUBLIC_MULTIPLIER = 15485863
WORD_MASK = (1 << 32) - 1


def philox_first_word(seed: int, subsequence: int) -> int:
    """First Philox4x32-10 word at cuRAND's zero stream offset."""
    x, y, z, w = 0, 0, subsequence & WORD_MASK, subsequence >> 32
    key0, key1 = seed & WORD_MASK, seed >> 32
    for _ in range(10):
        first, second = 0xD2511F53 * x, 0xCD9E8D57 * z
        x, y, z, w = (second >> 32) ^ y ^ key0, second & WORD_MASK, (first >> 32) ^ w ^ key1, first & WORD_MASK
        key0 = (key0 + 0x9E3779B9) & WORD_MASK
        key1 = (key1 + 0xBB67AE85) & WORD_MASK
    return x


def c4_acceptance_masks() -> tuple[frozenset[int], ...]:
    """Reconstruct the eight masks from the pinned CUDA randperm algorithm.

    Only the released C4 configuration is supported. With eight entries, each
    CUDA thread supplies the first random word for one key, and radix sort uses
    the lower nine bits. The published seeds produce no duplicate radix keys.
    """
    masks = []
    for previous in range(8):
        keys = [(philox_first_word(PUBLIC_MULTIPLIER * previous, thread) % WORD_MASK) & 511
                for thread in range(8)]
        if len(set(keys)) != len(keys):
            raise RuntimeError("CUDA duplicate-key shuffling is outside this configuration")
        masks.append(frozenset(sorted(range(8), key=keys.__getitem__)[:2]))
    return tuple(masks)


def transition_score(states: list[int], masks: tuple[frozenset[int], ...]) -> dict:
    n = max(0, len(states) - 1)
    green = sum(current in masks[previous] for previous, current in zip(states, states[1:]))
    z = (green - GREEN_FRACTION * n) / math.sqrt(n * GREEN_FRACTION * (1 - GREEN_FRACTION)) if n else None
    return {"sentences": len(states), "transitions": n, "green": green, "z": z}


def release_data(upstream: Path, limit: int | None = None) -> dict[str, list[list[str]]]:
    from datasets import load_from_disk
    from nltk.tokenize import sent_tokenize

    root = upstream / "semstamp-data"
    samples = load_from_disk(str(root / FIXTURE))[:limit]
    human = load_from_disk(str(root / "original-c4-texts"))[:limit]["text"]
    return {"clean": samples["text"], "pegasus": samples["para_text"],
            "human": [sent_tokenize(text) for text in human]}


def score_inputs(inputs: dict, args) -> dict:
    import torch

    sys.path.insert(0, str(args.upstream.resolve()))
    from sbert_lsh_model import SBERTLSHModel

    torch.set_num_threads(args.threads)
    masks = c4_acceptance_masks()
    if torch.cuda.is_available():
        from sampling_lsh_utils import get_mask_from_seed

        reference = tuple(frozenset(get_mask_from_seed(LSH_BITS, GREEN_FRACTION, prev).tolist())
                          for prev in range(8))
        if masks != reference:
            raise RuntimeError("Portable SemStamp masks differ from upstream CUDA masks")
    model = SBERTLSHModel(device="cpu", batch_size=args.batch_size, lsh_dim=LSH_BITS,
                        sbert_type="base", lsh_model_path=str(args.encoder.resolve()))
    unique = sorted(dict.fromkeys(sentence for rows in inputs.values() for row in rows for sentence in row), key=len)
    scores = {}
    for start in range(0, len(unique), args.batch_size):
        batch = unique[start:start + args.batch_size]
        scores.update(zip(batch, model.get_hash(batch)))
        if start % (50 * args.batch_size) == 0:
            print(f"Encoded {start + len(batch)}/{len(unique)} distinct sentences", flush=True)
    return {label: [transition_score([scores[sentence] for sentence in row], masks) for row in rows]
            for label, rows in inputs.items()}


def baseline_metrics(scores: dict) -> dict:
    import numpy as np
    from sklearn.metrics import roc_auc_score, roc_curve

    def values(label):
        return np.nan_to_num(np.asarray([s["z"] for s in scores[label]], dtype=float))

    negative = values("human")
    metrics = {}
    for label in ("clean", "pegasus"):
        positive = values(label)
        y = [0] * len(negative) + [1] * len(positive)
        predictions = np.concatenate((negative, positive))
        fpr, tpr, _ = roc_curve(y, predictions, drop_intermediate=False)
        metrics[label] = {"n_positive": len(positive), "n_human": len(negative),
                          "auroc": float(roc_auc_score(y, predictions)),
                          **{f"tpr_at_most_{target:g}_fpr": float(max(tpr[fpr <= target]))
                             for target in (0.01, 0.05)}}
    thresholds = np.arange(0, 6, 0.005)
    rates = np.mean(negative[:, None] > thresholds, axis=0)
    upstream = {}
    for target, low, high, fallback in (("0.01", 0.0095, 0.0104, 2.33), ("0.05", 0.045, 0.054, 0.0)):
        candidates = thresholds[(rates >= low) & (rates <= high)]
        threshold = float(candidates[-1]) if len(candidates) else fallback
        upstream[target] = {"threshold": threshold, "fallback": not len(candidates),
                            "fpr": float(np.mean(negative > threshold)),
                            "pegasus_tpr": float(np.mean(values("pegasus") > threshold))}
    return {"roc": metrics, "upstream_grid_policy": upstream}


def reference_boundaries(sentences: list[str], ocr: str) -> list[int]:
    """Project source sentence boundaries onto the OCR characters for review."""
    source = [character.casefold() for sentence in sentences for character in sentence if not character.isspace()]
    positions = [i for i, character in enumerate(ocr) if not character.isspace()]
    observed = [ocr[i].casefold() for i in positions]
    matcher = SequenceMatcher(a=source, b=observed, autojunk=False)
    blocks = matcher.get_matching_blocks()
    result = []
    cut = 0
    block_index = 0
    for sentence in sentences[:-1]:
        cut += sum(not character.isspace() for character in sentence)
        while blocks[block_index].a + blocks[block_index].size <= cut and blocks[block_index].size:
            block_index += 1
        block = blocks[block_index]
        index = block.b + max(0, cut - block.a)
        if index < len(positions):
            result.append(positions[index])
    return sorted(set(result) - {0})


def ocr_evaluation(args) -> dict:
    from nltk.tokenize import PunktTokenizer
    from rapidfuzz.distance import Levenshtein

    fixtures = json.loads(args.fixtures.read_text(encoding="utf-8"))
    review = json.loads(args.review.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    punkt = PunktTokenizer("english")
    inputs = {"source": [], "automatic": [], "oracle": []}
    diagnostics = []
    for row in fixtures:
        name, source, recognized = row["id"], row["source"], row["ocr"]
        projected = reference_boundaries(source, recognized)
        if name not in review:
            raise ValueError(f"missing manually verified boundaries for {name}")
        checked = review[name]
        if checked["ocr_sha256"] != sha256(recognized.encode("utf-8")).hexdigest():
            raise ValueError(f"recognized text differs from the reviewed transcript for {name}")
        oracle = checked["boundaries"]
        if oracle != sorted(set(oracle)) or any(not 0 < p < len(recognized) for p in oracle):
            raise ValueError(f"invalid oracle boundaries for {name}")
        spans = list(punkt.span_tokenize(recognized))
        automatic = [start for start, _ in spans[1:]]
        if any((not piece.strip()) for piece in split_at(recognized, oracle)):
            raise ValueError(f"empty oracle sentence for {name}")
        automatic_parts = split_at(recognized, automatic)
        oracle_parts = split_at(recognized, oracle)
        assert "".join(automatic_parts) == "".join(oracle_parts) == recognized
        inputs["source"].append(source)
        inputs["automatic"].append([part.strip() for part in automatic_parts])
        inputs["oracle"].append([part.strip() for part in oracle_parts])
        original = " ".join(" ".join(source).split())
        recovered = " ".join(recognized.split())
        diagnostics.append({"id": name, "class": row["class"], "row": row["row"], "profile": row["profile"],
                            "auto_boundaries": automatic, "oracle_boundaries": oracle,
                            "projected_boundaries": projected,
                            "boundary_matches": len(set(automatic) & set(oracle)),
                            "cer": Levenshtein.distance(original, recovered) / len(original),
                            "wer": Levenshtein.distance(original.split(), recovered.split()) / len(original.split())})
    scores = score_inputs(inputs, args)
    test_indexes = {sample["row"] for sample in diagnostics}
    controls = [score["z"] for i, score in enumerate(baseline["samples"]["human"])
                if i not in test_indexes and score["z"] is not None]
    threshold = sorted(controls)[-max(1, len(controls) // 20)]
    for index, row in enumerate(diagnostics):
        reference = baseline["samples"]["clean" if row["class"] == "watermarked" else "human"][row["row"]]
        if any(scores["source"][index][key] != reference[key] for key in ("sentences", "green")):
            raise ValueError(f"source score differs from the baseline for {row['id']}")
        row["scores"] = {label: dict(values[index], detected=values[index]["z"] is not None
                                     and values[index]["z"] > threshold) for label, values in scores.items()}
    return {"threshold": threshold, "calibration_human_count": len(controls), "nominal_alpha": 0.05,
            "calibration_fpr": sum(z > threshold for z in controls) / len(controls),
            "samples": diagnostics}


def split_at(text: str, boundaries: list[int]) -> list[str]:
    cuts = [0, *boundaries, len(text)]
    return [text[start:stop] for start, stop in zip(cuts, cuts[1:])]


def paired_ocr_sources(upstream: Path, n: int) -> list[dict]:
    data = release_data(upstream)
    records = []
    for row, (clean, human) in enumerate(zip(data["clean"], data["human"])):
        if not all(4 <= len(sentences) <= 20 for sentences in (clean, human)):
            continue
        for label, sentences in (("watermarked", clean), ("human", human)):
            records.append({"row": row, "class": label, "source": [s.strip() for s in sentences]})
        if len(records) >= 2 * n:
            return records
    raise ValueError("too few eligible source pairs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "sources", "ocr"))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("threads, batch size, and any sample limit must be positive")
    if args.mode == "sources":
        args.output.write_text(json.dumps(paired_ocr_sources(args.upstream, args.limit or 8), ensure_ascii=False),
                               encoding="utf-8")
        return
    if args.encoder is None:
        parser.error("--encoder is required for scoring")
    if args.mode == "baseline":
        samples = score_inputs(release_data(args.upstream, args.limit), args)
        result = {"sample_set": FIXTURE, "metrics": baseline_metrics(samples), "samples": samples}
    else:
        if None in (args.fixtures, args.review, args.baseline):
            parser.error("OCR mode requires --fixtures, --review, and --baseline")
        result = ocr_evaluation(args)
    result["encoder_revision"] = ENCODER_REVISION
    result["acceptance_masks"] = [sorted(mask) for mask in c4_acceptance_masks()]
    result["source_revision"] = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    result["data_revision"] = subprocess.check_output(["git", "-C", str(args.upstream / "semstamp-data"), "rev-parse", "HEAD"], text=True).strip()
    result["versions"] = {name: version(name) for name in ("torch", "transformers", "sentence-transformers", "NearPy", "nltk")}
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
