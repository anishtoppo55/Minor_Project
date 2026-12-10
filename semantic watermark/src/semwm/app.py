"""Web app: generate a watermarked document from a prompt, add a SemStamp watermark to a
document, or check a document for it.

    python -m semwm.app                      # local, http://127.0.0.1:7860 (watermarking is slow on CPU)
    python -m semwm.app --share --password X  # public share link, for running inside a Kaggle GPU notebook

The secret key comes from SEMWM_KEY (or --key-file) and is never shown; pages show only its
fingerprint (key_id). With --share the app is reachable by anyone with the link, so a password is
required: --password, SEMWM_APP_PASSWORD, or a random one printed at start.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .common import config as C

ALLOWED = (".docx", ".pdf", ".txt", ".md")
MAX_MB = 25


@dataclass
class Settings:
    n_bits: int = 4          # demo settings from the replay: 93% of ~30-sentence documents detected
    lmbd: float = 0.25
    margin: float = 0.0
    max_trials: int = 100
    candidates: int = 16
    temperature: float = 0.9
    min_similarity: float = 0.6
    alpha: float = 0.01


class Engine:
    """Holds the key and the models. The generation model is loaded on first use."""

    def __init__(self, key: str, device: str = "auto", model_path: str | None = None, workdir: str | None = None):
        from .encoders.sentence_encoder import SentenceEncoder
        from .rewrite.verify import key_id

        if len(key) < 12:
            raise ValueError("secret key must have at least 12 characters")
        self._key = key
        self.key_id = key_id(key)
        self.device = device
        self.model_path = model_path or C.GENERATOR_PATH
        self.encoder = SentenceEncoder(C.ENCODER_PATH, device=device)
        self.eval_encoder = SentenceEncoder(C.EVAL_ENCODER_PATH, device=device)
        self._lm = None
        self._lock = threading.Lock()          # one watermark job at a time (one GPU)
        self.workdir = Path(workdir or tempfile.mkdtemp(prefix="semwm_app_"))

    @property
    def lm(self):
        if self._lm is None:
            from .generation import load_lm

            self._lm = load_lm(self.model_path, device=self.device)
        return self._lm

    def generator_info(self) -> str:
        if self._lm is None:
            return f"{Path(self.model_path).name} (loads on first watermark)"
        return f"{Path(self.model_path).name} on {next(self._lm[0].parameters()).device}"

    def _job_dir(self, src: Path) -> Path:
        d = self.workdir / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        d.mkdir(parents=True)
        return d

    def watermark(self, path: str, s: Settings, on_sentence=None, paraphrase_check: bool = False) -> dict:
        from .attacks.paraphrase import LLMParaphraser
        from .rewrite.grounded import GroundedGenerator
        from .rewrite.pipeline import RewriteConfig, watermark_file

        src = check_upload(path)
        with self._lock:
            model, tok = self.lm
            job = self._job_dir(src)
            local = job / src.name
            shutil.copyfile(src, local)
            cfg = RewriteConfig(n_bits=s.n_bits, lmbd=s.lmbd, margin=s.margin, max_trials=s.max_trials,
                                candidates_per_call=s.candidates, min_similarity=s.min_similarity, alpha=s.alpha)

            def make_generator(plan):
                return GroundedGenerator(model, tok, plan, eval_encoder=self.eval_encoder,
                                         min_similarity=s.min_similarity, temperature=s.temperature)

            return watermark_file(local, job / "out", self._key, make_generator=make_generator,
                                  encoder=self.encoder, eval_encoder=self.eval_encoder, cfg=cfg,
                                  paraphraser=LLMParaphraser(model, tok, seed=3) if paraphrase_check else None,
                                  log=lambda m: print(m, flush=True), on_sentence=on_sentence,
                                  extra_meta={"generator": Path(self.model_path).name, "app": True})

    def generate(self, prompt: str, title: str, n_sentences: int, s: Settings, compare: bool = False,
                 on_sentence=None) -> dict:
        import re

        from .generation import LMSentenceGenerator
        from .rewrite.compose import STYLE, compose_document
        from .rewrite.pipeline import RewriteConfig

        if len(prompt) > 2000:
            raise ValueError("Prompt is too long (2000 characters at most).")
        with self._lock:
            model, tok = self.lm
            job = self._job_dir(Path(prompt[:20] or "prompt"))
            cfg = RewriteConfig(n_bits=s.n_bits, lmbd=s.lmbd, margin=s.margin, max_trials=s.max_trials,
                                candidates_per_call=s.candidates, alpha=s.alpha)
            stem = re.sub(r"[^a-z0-9]+", "_", (title or prompt).lower()).strip("_")[:40] or "generated"

            def make_generator(seed):
                return LMSentenceGenerator(model, tok, prompt.strip() + STYLE, max_new_tokens=72,
                                           temperature=s.temperature, seed=seed, repetition_penalty=1.05)

            return compose_document(prompt, job, self._key, make_generator=make_generator, encoder=self.encoder,
                                    cfg=cfg, n_sentences=n_sentences, title=title, compare=compare,
                                    log=lambda m: print(m, flush=True), on_sentence=on_sentence, stem=stem)

    def check(self, path: str, n_bits: int, lmbd: float, alpha: float) -> dict:
        from .common.config import SemStampConfig
        from .rewrite.verify import verify_file

        src = check_upload(path)
        return verify_file(src, self._key, self.encoder, alpha=alpha, cfg=SemStampConfig(n_bits=n_bits, lmbd=lmbd),
                           explain=True)


def check_upload(path: str | None) -> Path:
    if not path:
        raise ValueError("Upload a file first.")
    p = Path(path)
    if p.suffix.lower() not in ALLOWED:
        raise ValueError(f"Unsupported file type {p.suffix!r}. Use {', '.join(ALLOWED)}.")
    if p.stat().st_size > MAX_MB * 1024 * 1024:
        raise ValueError(f"File is larger than {MAX_MB} MB.")
    return p


# ---------------------------------------------------------------- rendering
def verdict_html(check: dict, title: str = "") -> str:
    if check.get("status") != "ok":
        color, word = "#8a6d00", "Inconclusive"
        detail = f"Only {check.get('evaluated_transitions', 0)} scorable sentence transitions; at least 4 are needed."
    else:
        detected = check["detected"]
        color, word = ("#1b7f3b", "Watermark detected") if detected else ("#a12a2a", "No watermark detected")
        detail = (f"{check['valid_transitions']} of {check['evaluated_transitions']} sentence transitions are valid "
                  f"(chance level {check['expected_ratio']:.0%}). p-value {check['p_value']:.2e}, "
                  f"z-score {check['z_score']:.2f}, threshold alpha {check['alpha']}.")
    head = f"<div style='font-size:0.9em;opacity:0.8'>{html.escape(title)}</div>" if title else ""
    return (f"<div style='border:2px solid {color};border-radius:8px;padding:12px 16px;margin:4px 0'>{head}"
            f"<div style='font-size:1.4em;font-weight:600;color:{color}'>{word}</div>"
            f"<div style='margin-top:4px'>{html.escape(detail)}</div></div>")


def sentences_html(rows: list[dict], limit: int = 400) -> str:
    if not rows:
        return "<p>No scorable sentences found.</p>"
    colors = {True: "#d7f5df", False: "#f8dcdc", None: "#ececec"}
    parts = ["<div style='line-height:1.9'>"]
    for r in rows[:limit]:
        tip = "first sentence (seeds the chain)" if r["valid"] is None else (
            "valid transition" if r["valid"] else "not a valid transition")
        parts.append(f"<span title='{tip}, region {r['region']}' style='background:{colors[r['valid']]};"
                     f"padding:2px 3px;border-radius:3px'>{html.escape(r['sentence'])}</span> ")
    parts.append("</div><p style='font-size:0.85em;opacity:0.8'>Green: transition into this sentence is valid for "
                 "your key. Red: not valid. Grey: first sentence. Unwatermarked text is green about a quarter of the "
                 "time by chance, so only the overall count is evidence.</p>")
    return "".join(parts)


def checks_table(checks: dict) -> list[list]:
    names = {"as_saved": "Watermarked file (as saved)", "pdf_text": "PDF copy", "source_document": "Original (control)",
             "wrong_key": "Wrong key (control)", "unwatermarked_same_prompt": "Same prompt, no watermark (control)"}
    rows = []
    for k, c in checks.items():
        if "p_value" not in c:
            continue
        label = names.get(k, k.replace("attack:", "Attack: ").replace("paraphrase:", "LLM paraphrase "))
        rows.append([label, f"{c['valid_transitions']}/{c['evaluated_transitions']}", f"{c['p_value']:.1e}",
                     "yes" if c["detected"] else "no"])
    return rows


# ---------------------------------------------------------------- UI
def build_ui(engine: Engine, defaults: Settings):
    import gradio as gr

    def do_watermark(path, n_bits, margin, candidates, max_trials, paraphrase_check, progress=gr.Progress()):
        try:
            s = Settings(n_bits=int(n_bits), lmbd=defaults.lmbd, margin=float(margin), max_trials=int(max_trials),
                         candidates=int(candidates), temperature=defaults.temperature,
                         min_similarity=defaults.min_similarity, alpha=defaults.alpha)
            progress(0, desc="Loading the model (first run only)")

            def on_sentence(done, total):
                progress(done / total, desc=f"Writing sentence {done} of {total}")

            r = engine.watermark(path, s, on_sentence=on_sentence, paraphrase_check=bool(paraphrase_check))
        except Exception as exc:  # shown to the user
            raise gr.Error(str(exc))
        files = [r["output_paths"][k] for k in ("docx", "pdf", "txt") if k in r["output_paths"]]
        report_path = Path(r["review_path"]).with_name(Path(r["review_path"]).name.replace(".review.md", ".report.json"))
        files.append(str(report_path))
        g = r["generation"]
        summary = (f"**{r['input']['sentences']} sentences rewritten** in {r['seconds']:.0f} s. "
                   f"Fallback rate {g['fallback_rate']:.0%} (sentences kept without a deliberate mark). "
                   f"Mean similarity to the original {r['fidelity']['mean_similarity']:.2f}. "
                   f"Settings: {s.n_bits} bits, margin {s.margin}. Key fingerprint `{engine.key_id}`.")
        review = Path(r["review_path"]).read_text(encoding="utf-8")
        return (verdict_html(r["checks"]["as_saved"], "Check of the saved watermarked file"), summary, files,
                checks_table(r["checks"]), review)

    def do_generate(prompt, title, n_sentences, n_bits, margin, compare, progress=gr.Progress()):
        try:
            s = Settings(n_bits=int(n_bits), lmbd=defaults.lmbd, margin=float(margin), max_trials=defaults.max_trials,
                         candidates=defaults.candidates, temperature=defaults.temperature, alpha=defaults.alpha)
            progress(0, desc="Loading the model (first run only)")

            def on_sentence(done, total):
                progress(done / total, desc=f"Writing sentence {done} of {total}")

            r = engine.generate(prompt or "", title or "", int(n_sentences), s, compare=bool(compare),
                                on_sentence=on_sentence)
        except Exception as exc:
            raise gr.Error(str(exc))
        paths = r["output_paths"]
        files = [paths[k] for k in ("docx", "pdf", "txt", "unwatermarked_txt", "report") if k in paths]
        g = r["generation"]
        summary = (f"**{r['sentences']} sentences** in {r['seconds']:.0f} s, "
                   f"{g['attempts_per_accepted_sentence']:.1f} candidates per sentence, fallback rate "
                   f"{g['fallback_rate']:.0%}. Settings: {s.n_bits} bits, margin {s.margin}. "
                   f"Key fingerprint `{engine.key_id}`.")
        text = r["text"]
        if r.get("unwatermarked_text"):
            text += "\n\n---\n\n**Same prompt without the watermark (control):**\n\n" + r["unwatermarked_text"]
        return verdict_html(r["checks"]["as_saved"], "Check of the saved document"), summary, text, files, \
            checks_table(r["checks"])

    def do_check(path, n_bits, lmbd, alpha):
        try:
            r = engine.check(path, int(n_bits), float(lmbd), float(alpha))
        except Exception as exc:
            raise gr.Error(str(exc))
        out = Path(tempfile.mkdtemp(dir=engine.workdir)) / (Path(path).stem + ".check.json")
        out.write_text(json.dumps(r, indent=2), encoding="utf-8")
        info = (f"File SHA-256 `{r['sha256'][:16]}…` · key fingerprint `{r['key_id']}` · "
                f"{n_bits} bits, lambda {lmbd}")
        return verdict_html(r["checks"]["as_saved"], Path(path).name), info, sentences_html(r.get("sentences", [])), str(out)

    with gr.Blocks(title="SemStamp document watermark") as ui:
        gr.Markdown("# SemStamp document watermark\n"
                    "Have the language model write a new watermarked text, add a meaning-level watermark to an "
                    "existing document by rewriting it, or check whether a document carries the watermark of this key.")
        gr.Markdown(f"Key fingerprint `{engine.key_id}` · generator `{Path(engine.model_path).name}` · "
                    f"device `{engine.device}`")
        with gr.Tab("Generate with watermark"):
            with gr.Row():
                with gr.Column(scale=1):
                    gen_prompt = gr.Textbox(label="What should the model write?", lines=4,
                                            placeholder="Write a short story about a lighthouse keeper who finds a "
                                                        "message in a bottle.")
                    gen_title = gr.Textbox(label="Title (optional)")
                    gen_n = gr.Slider(6, 60, value=15, step=1, label="Number of sentences")
                    gen_compare = gr.Checkbox(value=True, label="Also write an unwatermarked version for comparison")
                    with gr.Accordion("Settings", open=False):
                        gen_bits = gr.Slider(2, 6, value=defaults.n_bits, step=1, label="LSH bits")
                        gen_margin = gr.Slider(0.0, 0.03, value=defaults.margin, step=0.005,
                                               label="Margin (official 0.02; higher is more robust but slower)")
                    gen_btn = gr.Button("Generate", variant="primary")
                    gr.Markdown("The model writes one sentence at a time and keeps only sentences whose meaning "
                                "region is valid for your key. Short texts give weak evidence: use 15 sentences or "
                                "more.")
                with gr.Column(scale=2):
                    gen_verdict = gr.HTML()
                    gen_summary = gr.Markdown()
                    gen_text = gr.Markdown()
                    gen_files = gr.File(label="Downloads", file_count="multiple")
                    gen_table = gr.Dataframe(headers=["Check", "Valid", "p-value", "Detected"], label="Checks",
                                             wrap=True, column_widths=["46%", "18%", "20%", "16%"])
            gen_btn.click(do_generate, [gen_prompt, gen_title, gen_n, gen_bits, gen_margin, gen_compare],
                          [gen_verdict, gen_summary, gen_text, gen_files, gen_table], concurrency_limit=1)
        with gr.Tab("Add watermark"):
            with gr.Row():
                with gr.Column(scale=1):
                    wm_file = gr.File(label="Document (.docx, .pdf, .txt, .md)", file_types=list(ALLOWED),
                                      type="filepath")
                    with gr.Accordion("Settings", open=False):
                        wm_bits = gr.Slider(2, 6, value=defaults.n_bits, step=1, label="LSH bits")
                        wm_margin = gr.Slider(0.0, 0.03, value=defaults.margin, step=0.005,
                                              label="Margin (official 0.02; higher is more robust but rarely embeds)")
                        wm_cands = gr.Slider(4, 64, value=defaults.candidates, step=4, label="Candidates per batch")
                        wm_trials = gr.Slider(20, 300, value=defaults.max_trials, step=10,
                                              label="Max candidates per sentence")
                        wm_para = gr.Checkbox(value=False, label="Also test LLM paraphrase (slower)")
                    wm_btn = gr.Button("Add watermark", variant="primary")
                    gr.Markdown("DOCX files keep their layout; only prose paragraphs are rewritten. "
                                "A 50-sentence document takes about 10 to 15 minutes on a Kaggle T4. "
                                "Read the review before using the rewrite.")
                with gr.Column(scale=2):
                    wm_verdict = gr.HTML()
                    wm_summary = gr.Markdown()
                    wm_files = gr.File(label="Downloads", file_count="multiple")
                    wm_table = gr.Dataframe(headers=["Check", "Valid", "p-value", "Detected"],
                                            label="Checks run on the output", wrap=True,
                                            column_widths=["46%", "18%", "20%", "16%"])
                    with gr.Accordion("Review: original and rewrite side by side", open=False):
                        wm_review = gr.Markdown()
            wm_btn.click(do_watermark, [wm_file, wm_bits, wm_margin, wm_cands, wm_trials, wm_para],
                         [wm_verdict, wm_summary, wm_files, wm_table, wm_review], concurrency_limit=1)
        with gr.Tab("Check for watermark"):
            with gr.Row():
                with gr.Column(scale=1):
                    ck_file = gr.File(label="Document (.docx, .pdf, .txt, .md)", file_types=list(ALLOWED),
                                      type="filepath")
                    with gr.Accordion("Detection settings (must match the watermarking run)", open=False):
                        ck_bits = gr.Slider(2, 6, value=defaults.n_bits, step=1, label="LSH bits")
                        ck_lmbd = gr.Slider(0.125, 0.5, value=defaults.lmbd, step=0.125, label="Lambda (valid share)")
                        ck_alpha = gr.Dropdown([0.05, 0.01, 0.001, 0.0001], value=defaults.alpha,
                                               label="Significance level alpha")
                    ck_btn = gr.Button("Check document", variant="primary")
                with gr.Column(scale=2):
                    ck_verdict = gr.HTML()
                    ck_info = gr.Markdown()
                    ck_sents = gr.HTML()
                    ck_json = gr.File(label="Full result (JSON)")
            ck_btn.click(do_check, [ck_file, ck_bits, ck_lmbd, ck_alpha], [ck_verdict, ck_info, ck_sents, ck_json],
                         concurrency_limit=4)
        with gr.Tab("How it works"):
            gr.Markdown(ABOUT)
    return ui


ABOUT = """
**Generating.** The model writes new text from your prompt one sentence at a time. For each next sentence it
proposes several candidates, and only a candidate whose meaning region is valid for your key (given the previous
sentence) is kept. This is how the published SemStamp method works.

**Adding the watermark.** Each paragraph is split into sentences ("facts"). A language model rewrites the
facts one at a time. Every candidate sentence is embedded with the SemStamp sentence encoder, and random
hyperplanes chosen by the secret key turn the embedding into a region number. Given the region of the previous
sentence, the key marks a quarter of the regions as *valid*. The writer keeps a candidate only if it lands in a
valid region, so the finished document has far more valid transitions than chance.

**Checking.** The checker embeds each sentence of the uploaded document, rebuilds the regions with the same key,
and counts valid transitions. Unwatermarked text is valid about 25% of the time. The p-value is the chance of
seeing at least this many valid transitions in text without the watermark.

**Limits.**
* The rewrite changes the wording. Read the review: the model can repeat or reorder content.
* With margin 0 the mark survives PDF export, small edits and OCR noise, but not an LLM paraphrase.
* A detection shows the text was produced with this key. It does not prove who wrote the original.
* Short documents (under about ten sentences) cannot give strong evidence.
"""


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="auto")
    p.add_argument("--model", help="generation model folder (default models/Qwen2.5-0.5B-Instruct)")
    p.add_argument("--key-file")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a public share link (needs a password)")
    p.add_argument("--password", help="login password (default SEMWM_APP_PASSWORD or a random one)")
    p.add_argument("--n-bits", type=int, default=Settings.n_bits)
    p.add_argument("--margin", type=float, default=Settings.margin)
    p.add_argument("--preload", action="store_true", help="load the generation model at start")
    args = p.parse_args(argv)

    from .rewrite.cli import load_key

    engine = Engine(load_key(args.key_file), device=args.device, model_path=args.model)
    if args.preload:
        _ = engine.lm
    ui = build_ui(engine, Settings(n_bits=args.n_bits, margin=args.margin))
    auth = None
    password = args.password or os.environ.get("SEMWM_APP_PASSWORD")
    if args.share or password:
        if not password:
            password = secrets.token_urlsafe(9)
            print(f"\nLogin: user 'semwm', password {password}\n", flush=True)
        auth = ("semwm", password)
    ui.queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port, share=args.share,
                                                 auth=auth, max_file_size=f"{MAX_MB}mb",
                                                 allowed_paths=[str(engine.workdir)])


if __name__ == "__main__":
    main()
