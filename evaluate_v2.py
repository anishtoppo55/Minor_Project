"""V2 comparison: V0 hashing vs min-hash, with and without entropy-adaptive bias.

Each condition generates the same prompts with the same sampler seeds, then
detects on re-tokenised text. Token-substitution attacks are applied to the
re-tokenised ids (random replacement of a fraction of tokens) before detection.

Results go to experiments/v2_results.csv and experiments/v2_summary.csv.

Example:
    python evaluate_v2.py --num-prompts 10 --seeds 2
    python evaluate_v2.py --num-prompts 2 --seeds 1 --max-new-tokens 40 --no-ppl   # smoke test
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np
import pandas as pd

import config
from calibrated import detect_calibrated
from config import WatermarkConfig
from detect import WatermarkDetector, detect_token_ids, scan_windows
from evaluate import Runner, metadata, save, save_texts

CONDITIONS = {
    "v0": dict(hash_mode="ordered"),
    "min": dict(hash_mode="min"),
    "v0+entropy": dict(hash_mode="ordered", entropy_threshold=None),
    "min+entropy": dict(hash_mode="min", entropy_threshold=None),
}


def substitute(ids: list[int], fraction: float, vocab_size: int, rng: np.random.Generator) -> list[int]:
    """Replace a random `fraction` of tokens with random vocabulary ids."""
    out = list(ids)
    if fraction <= 0 or not out:
        return out
    count = int(round(fraction * len(out)))
    for i in rng.choice(len(out), size=count, replace=False):
        out[int(i)] = int(rng.integers(vocab_size))
    return out


def score_row(r: Runner, sample: dict, cfg: WatermarkConfig, watermarked: bool, condition: str,
              attack: float, rng: np.random.Generator) -> dict:
    detector = WatermarkDetector(r.tokenizer, r.vocab_size, cfg)
    ids = substitute(detector.tokenize(sample["text"]), attack, r.vocab_size, rng)
    v0 = detect_token_ids(ids, r.vocab_size, cfg)
    cal = detect_calibrated(ids, r.vocab_size, cfg)
    scan = scan_windows(ids, r.vocab_size, cfg, window=100, stride=25)
    return {
        "condition": condition,
        "watermarked": watermarked,
        "attack_substitution": attack,
        "prompt_id": sample["prompt_id"],
        "seed": sample["seed"],
        "num_generated_tokens": sample["num_tokens"],
        "tokens_evaluated": v0["tokens_evaluated"],
        "green_ratio": v0["green_ratio"],
        "z_score": v0["z_score"],
        "detected": v0["watermark_detected"],
        "calibrated_p": cal["p_value"],
        "detected_calibrated": cal["watermark_detected"],
        "scan_p": scan["p_value"],
        "detected_scan": scan["watermark_detected"],
        "perplexity": sample["perplexity"],
        "repetition_3gram": sample["repetition_3gram"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num-prompts", type=int, default=10)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    p.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    p.add_argument("--top-p", type=float, default=config.TOP_P)
    p.add_argument("--delta", type=float, default=config.WATERMARK_DELTA)
    p.add_argument("--gamma", type=float, default=config.GREEN_FRACTION)
    p.add_argument("--context-width", type=int, default=config.CONTEXT_WIDTH)
    p.add_argument("--threshold", type=float, default=config.Z_THRESHOLD)
    p.add_argument("--entropy-threshold", type=float, default=0.5,
                   help="nats; used by the +entropy conditions")
    p.add_argument("--attacks", type=float, nargs="+", default=[0.0, 0.1, 0.3],
                   help="fractions of tokens randomly substituted before detection")
    p.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    p.add_argument("--no-ppl", action="store_true")
    args = p.parse_args()

    r = Runner(args)
    t0 = time.time()
    rng = np.random.default_rng(config.EXPERIMENT_SEED)
    normal = r.generate(None, r.gen_cfg)
    save_texts(normal, "normal", "v2")

    rows = []
    cfgs = {}
    for name in args.conditions:
        options = {k: (args.entropy_threshold if v is None else v) for k, v in CONDITIONS[name].items()}
        cfgs[name] = replace(r.wm_cfg, **options)
        samples = r.generate(cfgs[name], r.gen_cfg)
        save_texts(samples, "watermarked", f"v2_{name}")
        for attack in args.attacks:
            rows += [score_row(r, s, cfgs[name], True, name, attack, rng) for s in samples]
            # Unwatermarked text scored by this condition's detector gives its false-positive rate.
            rows += [score_row(r, s, cfgs[name], False, name, attack, rng) for s in normal]

    df = pd.DataFrame(rows)
    meta = metadata(r.args, r.wm_cfg, r.gen_cfg, r.model)
    meta["conditions"] = {k: v.public_dict() for k, v in cfgs.items()}
    keys = ["condition", "watermarked", "attack_substitution"]
    save(df, "v2", meta, keys)
    rates = (df.groupby(keys)[["detected", "detected_calibrated", "detected_scan"]].mean().reset_index())
    rates.to_csv(config.EXPERIMENTS_DIR / "v2_detection_rates.csv", index=False)
    print("Detection rates (fraction flagged; watermarked=False rows are false positives):\n"
          + rates.round(3).to_string(index=False))
    print(f"Done in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
