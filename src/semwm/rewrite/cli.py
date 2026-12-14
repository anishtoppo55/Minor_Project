"""Command line for watermarking and verifying documents.

    python -m semwm.rewrite watermark report.docx --out-dir out/
    python -m semwm.rewrite verify out/report.watermarked.docx --roundtrip pdf ocr

The secret key is read from the SEMWM_KEY environment variable, or from the file
given with --key-file. It is never printed or written; reports store only a short
fingerprint (key_id).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ..common import config as C


def load_key(key_file: str | None, required: bool = True) -> str | None:
    """Key from --key-file (a key file saved by the app, or a file holding just the key) or SEMWM_KEY."""
    from ..keys import parse_key_text, validate_key

    try:
        if key_file:
            return parse_key_text(Path(key_file).read_text(encoding="utf-8"))
        if os.environ.get("SEMWM_KEY", "").strip():
            return validate_key(os.environ["SEMWM_KEY"])
    except (OSError, ValueError) as exc:
        sys.exit(f"Key problem: {exc}")
    if required:
        sys.exit("Set a secret key of at least 12 characters in SEMWM_KEY or pass --key-file.")
    return None


def cmd_watermark(args) -> None:
    from ..attacks.paraphrase import LLMParaphraser
    from ..encoders.sentence_encoder import SentenceEncoder
    from ..generation import load_lm
    from .grounded import GroundedGenerator
    from .pipeline import RewriteConfig, watermark_file

    key = load_key(args.key_file)
    cfg = RewriteConfig(n_bits=args.n_bits, lmbd=args.lmbd, margin=args.margin, max_trials=args.max_trials, candidates_per_call=args.candidates,
                        min_similarity=args.min_similarity, alpha=args.alpha, write_pdf=not args.no_pdf)
    model_path = args.model or C.GENERATOR_PATH
    model, tok = load_lm(model_path, device=args.device)
    encoder = SentenceEncoder(C.ENCODER_PATH, device=args.device)
    eval_encoder = SentenceEncoder(C.EVAL_ENCODER_PATH, device=args.device)
    paraphraser = LLMParaphraser(model, tok, seed=3) if args.paraphrase_check else None
    print(f"generator {Path(model_path).name} on {next(model.parameters()).device}", flush=True)

    def make_generator(plan, token_cfg=None):
        return GroundedGenerator(model, tok, plan, eval_encoder=eval_encoder, min_similarity=args.min_similarity,
                                 temperature=args.temperature, seed=args.seed, token_cfg=token_cfg)

    inputs = [Path(p) for p in args.inputs]
    summary = []
    for path in inputs:
        try:
            r = watermark_file(path, args.out_dir, key, make_generator=make_generator, encoder=encoder,
                               eval_encoder=eval_encoder, cfg=cfg, paraphraser=paraphraser,
                               extra_meta={"generator": Path(model_path).name})
            summary.append({"file": path.name, "verdict": r["verdict"],
                            "fallback_rate": r["generation"]["fallback_rate"], "seconds": r["seconds"]})
        except Exception as exc:
            print(f"{path.name}: FAILED: {exc}", flush=True)
            summary.append({"file": path.name, "error": str(exc)})
    Path(args.out_dir, "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def detection_settings(path: Path, n_bits: int | None, lmbd: float | None) -> tuple[int, float, str]:
    """Bits and lambda must match the watermarking run: take them from <stem>.report.json when present."""
    report = Path(str(path).rsplit(".watermarked.", 1)[0] + ".watermarked.report.json")
    cfg = json.loads(report.read_text(encoding="utf-8")).get("config", {}) if report.exists() else {}
    source = "report" if cfg else "default"
    bits = n_bits if n_bits is not None else int(cfg.get("n_bits", 3))
    lam = lmbd if lmbd is not None else float(cfg.get("lmbd", 0.25))
    if n_bits is not None or lmbd is not None:
        source = "command line"
    return bits, lam, source


def cmd_verify(args) -> None:
    from ..common.config import SemStampConfig
    from ..encoders.sentence_encoder import SentenceEncoder
    from .verify import verify_file

    key = load_key(args.key_file)
    encoder = SentenceEncoder(C.ENCODER_PATH, device=args.device)
    for path in args.files:
        bits, lam, source = detection_settings(Path(path), args.n_bits, args.lmbd)
        report = verify_file(path, key, encoder, alpha=args.alpha, roundtrips=tuple(args.roundtrip),
                             cfg=SemStampConfig(n_bits=bits, lmbd=lam))
        report["detection_settings"] = {"n_bits": bits, "lmbd": lam, "from": source}
        print(f"{Path(path).name}: {report['verdict']}  [{bits} bits, lambda {lam}, from {source}]")
        for name, check in report["checks"].items():
            if name != "as_saved":
                if "valid_transitions" in check:
                    detail = (f"{check['valid_transitions']}/{check['evaluated_transitions']} valid, "
                              f"p = {check['p_value']:.2e}, detected = {check['detected']}")
                elif "p_value" in check:
                    detail = (f"{check['tokens_evaluated']:.0f} tokens, {check['green_ratio']:.0%} green, "
                              f"p = {check['p_value']:.2e}, detected = {check['detected']}")
                else:
                    detail = check.get("status", "")
                print(f"  {name}: {detail}")
        if args.json:
            out = Path(path).with_suffix(".verify.json")
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"  report: {out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m semwm.rewrite", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watermark", help="rewrite documents with a SemStamp watermark")
    w.add_argument("inputs", nargs="+", help=".docx, .pdf, .txt or .md files")
    w.add_argument("--out-dir", default="watermarked")
    w.add_argument("--model", help="generation model folder (default: models/Qwen2.5-0.5B-Instruct)")
    w.add_argument("--device", default="auto")
    w.add_argument("--n-bits", type=int, default=3, help="LSH bits (official 3)")
    w.add_argument("--lmbd", type=float, default=0.25, help="share of valid regions (official 0.25)")
    w.add_argument("--margin", type=float, default=0.02)
    w.add_argument("--max-trials", type=int, default=100)
    w.add_argument("--candidates", type=int, default=16, help="candidates generated per batch")
    w.add_argument("--temperature", type=float, default=0.9)
    w.add_argument("--min-similarity", type=float, default=0.6, help="candidate vs the fact it restates")
    w.add_argument("--alpha", type=float, default=0.01)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--no-pdf", action="store_true")
    w.add_argument("--paraphrase-check", action="store_true", help="also test LLM paraphrase P1/P2 (slow on CPU)")
    w.add_argument("--key-file")
    w.set_defaults(func=cmd_watermark)
    v = sub.add_parser("verify", help="check documents for the watermark")
    v.add_argument("files", nargs="+")
    v.add_argument("--roundtrip", nargs="*", default=[], choices=["pdf", "ocr"])
    v.add_argument("--alpha", type=float, default=0.01)
    v.add_argument("--n-bits", type=int, help="LSH bits used when watermarking (default: from the report, else 3)")
    v.add_argument("--lmbd", type=float, help="valid share used when watermarking (default: from the report, else 0.25)")
    v.add_argument("--device", default="auto")
    v.add_argument("--json", action="store_true", help="write <file>.verify.json")
    v.add_argument("--key-file")
    v.set_defaults(func=cmd_verify)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
