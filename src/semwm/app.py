"""Web app: generate a watermarked document from a prompt, add a SemStamp watermark to a
document, or check a document for it.

    python -m semwm.app                      # local, http://127.0.0.1:7860 (watermarking is slow on CPU)
    python -m semwm.app --share --password X  # public share link, for running inside a Kaggle GPU notebook

Users can generate a key on the Key page, download it as a key file and load it again later.
SEMWM_KEY (or --key-file) sets an optional server key used when no user key is loaded. Keys
are never shown after loading; pages show only a fingerprint (key_id). With --share the app is reachable by anyone with the link, so a password is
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
    mark: str = "both"       # which watermark to write: "both", "sentence" (SemStamp) or "token"
    token_delta: float = 2.0


TOKEN_DELTA_RANGE = (0.5, 5.0)

# (label, value) pairs for the watermark selectors on the Generate, Add and Check pages
MARK_CHOICES = [("Both (SemStamp + token)", "both"), ("SemStamp only (sentence meaning)", "sentence"),
                ("Token only (word choice)", "token")]
CHECK_CHOICES = [("Auto-detect", "auto")] + MARK_CHOICES
MARK_HELP = ("Choose which watermark to write. **SemStamp** hides the mark in sentence meaning, **token** in word "
             "choice, **both** uses the two together for the strongest evidence.")


def validate_mark(value, allow_auto: bool = False) -> str:
    allowed = [v for _, v in (CHECK_CHOICES if allow_auto else MARK_CHOICES)]
    if value not in allowed:
        raise ValueError(f"Watermark type must be one of: {', '.join(allowed)}.")
    return value


def validate_token_delta(value) -> float:
    try:
        delta = float(value)
    except (TypeError, ValueError):
        raise ValueError("Token strength (delta) must be a number.")
    if not TOKEN_DELTA_RANGE[0] <= delta <= TOKEN_DELTA_RANGE[1]:
        raise ValueError(f"Token strength (delta) must be between {TOKEN_DELTA_RANGE[0]} and {TOKEN_DELTA_RANGE[1]}.")
    return delta


class Engine:
    """Holds the models and an optional server key. The generation model is loaded on first use.

    Every operation takes the key to use; `None` falls back to the server key (SEMWM_KEY or a
    notebook secret). Keys are never logged or written to disk by the engine.
    """

    def __init__(self, key: str | None = None, device: str = "auto", model_path: str | None = None,
                 workdir: str | None = None):
        from .encoders.sentence_encoder import SentenceEncoder
        from .keys import key_id, validate_key

        self._key = validate_key(key) if key else None
        self.key_id = key_id(self._key) if self._key else None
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

    def resolve_key(self, key: str | None) -> str:
        from .keys import validate_key

        if key:
            return validate_key(key)
        if self._key:
            return self._key
        raise ValueError("No key set. Open the Key page to generate a key or load your key file.")

    def _job_dir(self, src: Path) -> Path:
        d = self.workdir / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        d.mkdir(parents=True)
        return d

    def watermark(self, path: str, s: Settings, on_sentence=None, paraphrase_check: bool = False,
                  key: str | None = None) -> dict:
        from .attacks.paraphrase import LLMParaphraser
        from .rewrite.grounded import GroundedGenerator
        from .rewrite.pipeline import RewriteConfig, watermark_file

        src = check_upload(path)
        secret_key = self.resolve_key(key)
        with self._lock:
            model, tok = self.lm
            job = self._job_dir(src)
            local = job / src.name
            shutil.copyfile(src, local)
            cfg = RewriteConfig(n_bits=s.n_bits, lmbd=s.lmbd, margin=s.margin, max_trials=s.max_trials,
                                candidates_per_call=s.candidates, min_similarity=s.min_similarity, alpha=s.alpha,
                                mode=validate_mark(s.mark),
                                token_delta=validate_token_delta(s.token_delta))

            def make_generator(plan, token_cfg=None):
                return GroundedGenerator(model, tok, plan, eval_encoder=self.eval_encoder,
                                         min_similarity=s.min_similarity, temperature=s.temperature,
                                         token_cfg=token_cfg)

            return watermark_file(local, job / "out", secret_key, make_generator=make_generator,
                                  encoder=self.encoder, eval_encoder=self.eval_encoder, cfg=cfg,
                                  paraphraser=LLMParaphraser(model, tok, seed=3) if paraphrase_check else None,
                                  log=lambda m: print(m, flush=True), on_sentence=on_sentence,
                                  extra_meta={"generator": Path(self.model_path).name, "app": True})

    def generate(self, prompt: str, title: str, n_sentences: int, s: Settings, compare: bool = False,
                 on_sentence=None, key: str | None = None) -> dict:
        import re

        from .generation import LMSentenceGenerator
        from .rewrite.compose import STYLE, compose_document
        from .rewrite.pipeline import RewriteConfig

        if len(prompt) > 2000:
            raise ValueError("Prompt is too long (2000 characters at most).")
        secret_key = self.resolve_key(key)
        with self._lock:
            model, tok = self.lm
            job = self._job_dir(Path(prompt[:20] or "prompt"))
            cfg = RewriteConfig(n_bits=s.n_bits, lmbd=s.lmbd, margin=s.margin, max_trials=s.max_trials,
                                candidates_per_call=s.candidates, alpha=s.alpha,
                                mode=validate_mark(s.mark),
                                token_delta=validate_token_delta(s.token_delta))
            stem = re.sub(r"[^a-z0-9]+", "_", (title or prompt).lower()).strip("_")[:40] or "generated"

            def make_generator(seed, token_cfg=None):
                return LMSentenceGenerator(model, tok, prompt.strip() + STYLE, max_new_tokens=72,
                                           temperature=s.temperature, seed=seed, repetition_penalty=1.05,
                                           token_cfg=token_cfg)

            return compose_document(prompt, job, secret_key, make_generator=make_generator, encoder=self.encoder,
                                    cfg=cfg, n_sentences=n_sentences, title=title, compare=compare,
                                    log=lambda m: print(m, flush=True), on_sentence=on_sentence, stem=stem)

    def check(self, path: str, n_bits: int, lmbd: float, alpha: float, key: str | None = None,
              mode: str = "auto") -> dict:
        from .common.config import SemStampConfig
        from .rewrite.verify import verify_file

        src = check_upload(path)
        return verify_file(src, self.resolve_key(key), self.encoder, alpha=alpha,
                           cfg=SemStampConfig(n_bits=n_bits, lmbd=lmbd), explain=True,
                           mode=validate_mark(mode, allow_auto=True))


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


def headline_html(r: dict, title: str = "") -> str:
    """Big verdict box. Follows the combined p of the marks present; sentence-only results use the sentence test."""
    marks = r.get("marks") or {}
    if r.get("mode", "sentence") == "sentence" or marks.get("p_combined") is None:
        return verdict_html(r["checks"]["as_saved"], title)
    pc, alpha = marks["p_combined"], marks["alpha"]
    color, word = ("#1b7f3b", "Watermark detected") if marks["detected"] else ("#a12a2a", "No watermark detected")
    parts = [f"{n} p {_fmt_p(marks.get(k))}" for n, k in (("token", "p_token"), ("sentence", "p_sentence"))
             if marks.get(k) is not None]
    detail = f"Combined p-value {pc:.2e} ({', '.join(parts)}), threshold alpha {alpha}."
    head = f"<div style='font-size:0.9em;opacity:0.8'>{html.escape(title)}</div>" if title else ""
    return (f"<div style='border:2px solid {color};border-radius:8px;padding:12px 16px;margin:4px 0'>{head}"
            f"<div style='font-size:1.4em;font-weight:600;color:{color}'>{word}</div>"
            f"<div style='margin-top:4px'>{html.escape(detail)}</div></div>")


def generation_marks(r: dict) -> dict:
    """Shape a watermark/generate report like a verify report so headline_html can render it."""
    from .rewrite.verify import _p_or_none

    mode, checks = (r.get("config") or {}).get("mode", "sentence"), r["checks"]
    if mode == "sentence":
        return {"mode": "sentence", "checks": checks}
    from .rewrite.token_check import combined_p

    tok = checks.get("token") or {}
    p_tok = _p_or_none(tok) if tok.get("status") == "ok" else None
    p_sen = _p_or_none(checks["as_saved"]) if mode == "both" else None
    pc = combined_p(p_tok, p_sen)
    alpha = checks["as_saved"].get("alpha", 0.01)
    return {"mode": mode, "checks": checks,
            "marks": {"p_token": p_tok, "p_sentence": p_sen, "p_combined": pc, "alpha": alpha,
                      "detected": bool(pc is not None and pc <= alpha)}}


def _fmt_p(p) -> str:
    return "n/a" if p is None else f"{p:.1e}"


def marks_table(r: dict) -> list[list]:
    """Three rows for the Check page: token mark, sentence mark, combined (Bonferroni)."""
    marks = r.get("marks") or {}
    alpha = marks.get("alpha", 0.01)
    tok, sen = r["checks"].get("token") or {}, r["checks"].get("as_saved") or {}

    def row(name, p, detail):
        yes = "n/a" if p is None else ("yes" if p <= alpha else "no")
        return [name, detail, _fmt_p(p), yes]

    tok_detail = (f"{tok['tokens_evaluated']:.0f} tokens, {tok['green_ratio']:.0%} green"
                  if tok.get("tokens_evaluated") is not None else str(tok.get("status", "not checked")))
    sen_detail = (f"{sen['valid_transitions']}/{sen['evaluated_transitions']} transitions valid"
                  if "valid_transitions" in sen else str(sen.get("status", "not checked")))
    return [row("Token mark", marks.get("p_token"), tok_detail),
            row("Sentence mark", marks.get("p_sentence"), sen_detail),
            row("Combined (2 x smaller p)", marks.get("p_combined"), "Bonferroni over the two marks")]


def best_region_html(r: dict) -> str:
    """Callout for the strongest page/window of a long PDF (empty when there is none)."""
    reg = r.get("best_region")
    if not reg:
        return ""
    colour = "#1b7f3b" if reg.get("significant") else "#6b7a85"
    snippet = reg.get("text", "")
    snippet = snippet if len(snippet) <= 400 else snippet[:400] + "..."
    return (f"<div style='border-left:4px solid {colour};padding:8px 12px;margin:6px 0;background:#f3f3f1'>"
            f"<b>Best region:</b> page {reg['page']}, adjusted p {reg['adjusted_p']:.1e} "
            f"({reg.get('candidate_count', '?')} windows searched)."
            f"<div style='margin-top:4px;font-size:0.9em'>{html.escape(snippet)}</div></div>")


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
             "wrong_key": "Wrong key (control)",
             "token": "Token mark (as saved)", "token_wrong_key": "Token mark, wrong key (control)",
             "pdf_text_token": "PDF copy, token mark", "ocr_token": "OCR copy, token mark", "unwatermarked_same_prompt": "Same prompt, no watermark (control)"}
    rows = []
    for k, c in checks.items():
        if "p_value" not in c:
            continue
        label = names.get(k, k.replace("attack:", "Attack: ").replace("paraphrase:", "LLM paraphrase "))
        counts = (f"{c['valid_transitions']}/{c['evaluated_transitions']}" if "valid_transitions" in c
                  else f"{c['tokens_evaluated']:.0f} tokens, {c['green_ratio']:.0%} green")
        rows.append([label, counts, f"{c['p_value']:.1e}",
                     "yes" if c["detected"] else "no"])
    return rows



# ---------------------------------------------------------------- Parth's examples
# examples/spotify holds a pair written with Parth's token watermark: document-a.docx is
# unmarked, document-b.docx is marked with his example key. His edit-and-bury pipeline
# (kgw_baseline/demo_pipeline.py) edits a passage and hides it in a long PDF.
SPOTIFY_DIR = Path(__file__).resolve().parents[2] / "examples" / "spotify"
PARTH_EXAMPLE_KEY = "CHANGE_THIS_KEY"   # his config default; a public demo key, not a secret
BURY_PAGES = 30


def _token_report(text: str, token_key: str, alpha: float, scan: dict | None = None) -> dict:
    """A verify_file-shaped report holding only the token mark, so marks_table() can show it."""
    from .rewrite.token_check import token_detect

    tok = token_detect(text, token_key, 2.5 if token_key == PARTH_EXAMPLE_KEY else 2.0, 0.5, 4, alpha)
    p = float(tok["p_value"]) if tok.get("status") == "ok" else None
    report = {"checks": {"token": tok, "as_saved": {"status": "not_applicable"}},
              "marks": {"p_token": p, "p_sentence": None, "p_combined": p, "alpha": alpha,
                        "detected": bool(p is not None and p <= alpha)}}
    if scan is not None:
        report["best_region"] = scan["best_region_summary"]
    return report


def spotify_example(alpha: float = 0.01) -> dict:
    """Token check of Parth's Spotify A/B pair with his key. Returns {"A": report, "B": report}."""
    from .rewrite.document_io import read_document

    out = {}
    for label in ("A", "B"):
        doc = read_document(SPOTIFY_DIR / f"document-{label.lower()}.docx")
        text = " ".join(b if isinstance(b, str) else getattr(b, "text", "") for b in doc.blocks)
        out[label] = _token_report(text, PARTH_EXAMPLE_KEY, alpha)
    return out


def bury_example(workdir: Path, alpha: float = 0.01, seed: int = 7, pages: int = BURY_PAGES) -> tuple[Path, dict, dict]:
    """Edit (reword, shorten) the marked Spotify document and bury it in a long PDF of other text.

    Returns (pdf path, report with best_region, ground truth {target_page, ...}).
    """
    from .kgw.adapter import _ensure_parent_on_path
    from .rewrite.document_io import read_document
    from .rewrite.token_check import scan_pdf_regions

    _ensure_parent_on_path()
    from demo_pipeline import build_packet

    doc = read_document(SPOTIFY_DIR / "document-b.docx")
    text = " ".join(b if isinstance(b, str) else getattr(b, "text", "") for b in doc.blocks)
    pdf, truth = build_packet(text, ["reword", "shorten"], seed, pages)
    path = Path(tempfile.mkdtemp(dir=workdir)) / "edited_and_buried.pdf"
    path.write_bytes(pdf)
    scan = scan_pdf_regions(path, PARTH_EXAMPLE_KEY, 2.5, 0.5, 4, alpha)
    report = _token_report(" ".join(p["text"] for p in scan["pages"]), PARTH_EXAMPLE_KEY, alpha, scan)
    return path, report, truth


# ---------------------------------------------------------------- look and feel
NAVY, NAVY_CARD, ORANGE, INK_SOFT, PAPER = "#0d3447", "#174b60", "#ef5d23", "#6b7a85", "#f3f3f1"

LOGO_HTML = ("<div class='logo'><svg width='30' height='26' viewBox='0 0 30 26' aria-hidden='true'>"
             "<path d='M3 22 C3 8, 13 4, 15 12 C17 20, 27 16, 27 4' fill='none' stroke='#ef5d23' stroke-width='5' "
             "stroke-linecap='round'/></svg><span>SemStamp</span></div>")
HERO_HTML = ("<div class='hero'><h1>Watermark Text<br>by Its Meaning</h1>"
             "<p>Hide a secret, checkable signal in what a language model writes. Generate new text, watermark your "
             "own documents, and verify any file with your private key.</p></div>")
CARDS = {
    "generate": ("Generate", "Write with a Watermark",
                 "Give the model a prompt. It writes sentence by sentence and keeps only sentences that fit your key.",
                 False),
    "watermark": ("Rewrite", "Watermark a Document",
                  "Upload a DOCX or PDF. Its prose is reworded fact by fact while layout, headings and tables stay.",
                  True),
    "check": ("Verify", "Check for the Watermark",
              "Upload any file to see the verdict, the p-value and every sentence coloured by your key.", False),
}


DOWNLOAD_JS = """(text, name) => {
  if (!text) { alert('Generate or load a key first.'); return []; }
  const url = URL.createObjectURL(new Blob([text], {type: 'text/plain'}));
  const a = document.createElement('a'); a.href = url; a.download = name || 'semwm-key.txt';
  document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  return [];
}"""

KEY_HELP = """
**Keep the key file safe.** Anyone with it can add your watermark or check for it. Store it in a password
manager or a private folder, and keep a backup: without it you cannot verify your documents later.

**Use the same key everywhere.** A document watermarked with one key is only detected with that same key.
The file also works on the command line: `python -m semwm.rewrite verify doc.docx --key-file semwm-key-....txt`.

**Where the key goes.** The key is created on the server and sent to your browser, which saves the file
locally. While you use the app it is held in your browser session and sent with each request over the app's
HTTPS link; it is not written to disk or logged. *Remember on this device* keeps it in this browser's local
storage, which anyone using this browser profile could read: leave it off on shared computers.

Reports show only the **fingerprint**, a short code that identifies the key without revealing it.
"""


def page_head(title: str, subtitle: str) -> str:
    return f"<div class='page-head'><h2>{html.escape(title)}</h2><p>{html.escape(subtitle)}</p></div>"


# Always use the light theme: the design paints light backgrounds, so Gradio's dark theme (picked when the
# browser or system prefers dark) would give white text on white. Redirect to ?__theme=light and keep the
# 'dark' class off the page if anything adds it later.
FORCE_LIGHT_JS = """<script>
(function () {
  var url = new URL(window.location.href);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.toString());
    return;
  }
  function light() {
    document.documentElement.classList.remove('dark');
    if (document.body) document.body.classList.remove('dark');
  }
  var watch = function (el) {
    if (el) new MutationObserver(light).observe(el, {attributes: true, attributeFilter: ['class']});
  };
  light();
  watch(document.documentElement);
  if (document.body) { watch(document.body); }
  else { document.addEventListener('DOMContentLoaded', function () { light(); watch(document.body); }); }
})();
</script>"""

HEAD = (FORCE_LIGHT_JS + "<meta name='color-scheme' content='light'>"
        "<link rel='preconnect' href='https://fonts.googleapis.com'>"
        "<link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700"
        "&display=swap'>")

CSS = """
:root, .dark { color-scheme: light; --navy: #0d3447; --navy-card: #174b60; --orange: #ef5d23; --soft: #6b7a85; --paper: #f3f3f1; }
body, gradio-app, .gradio-container { background: var(--paper) !important; }
.gradio-container {
  font-family: 'Space Grotesk', 'DejaVu Sans', Arial, sans-serif !important; color: var(--navy);
  width: 100% !important; max-width: 1280px !important; margin: 0 auto !important; padding: 0 24px 40px !important;
  background-image: repeating-linear-gradient(90deg, transparent 0, transparent calc(16.666% - 1px),
                    rgba(13, 52, 71, .07) calc(16.666% - 1px), rgba(13, 52, 71, .07) 16.666%) !important;
}
footer { display: none !important; }
.gradio-container .prose, .gradio-container p, .gradio-container label span { font-family: inherit !important; }

/* top bar */
#topbar { align-items: center; padding: 14px 0; border-bottom: 1px solid rgba(13,52,71,.08); margin-bottom: 8px;
          background: transparent; gap: 12px; }
#topbar > * { flex: 1 1 0; }
.logo svg { flex: 0 0 auto; width: 30px; height: 26px; }
#main-tabs, #main-tabs > div, #main-tabs .tabitem { width: 100% !important; }
#main-tabs .label-wrap { overflow: hidden !important; }
#main-tabs .label-wrap span { white-space: normal; text-align: left; }
.logo { display: flex; align-items: center; gap: 8px; font-size: 26px; font-weight: 600; color: var(--navy); }
#nav { justify-content: center; gap: 8px; flex-wrap: nowrap; background: transparent; }
button.nav-pill, button.cta, button.card-link { flex: 0 0 auto !important; width: auto !important;
                                                min-width: max-content !important; }
button.nav-pill { border-radius: 999px !important; padding: 7px 18px !important; font-weight: 500 !important;
                  font-size: 14px !important; box-shadow: none !important; }
button.nav-pill.secondary { background: #fff !important; color: var(--navy) !important;
                            border: 1px solid rgba(13,52,71,.18) !important; }
button.nav-pill.primary { background: var(--navy) !important; color: #fff !important; border: 1px solid var(--navy) !important; }

/* hide the built-in tab strip: the pills drive the tabs */
#main-tabs > .tab-wrapper, #main-tabs > div > [role='tablist'], #main-tabs [role='tablist'] { display: none !important; }
#main-tabs, #main-tabs > div { border: none !important; background: transparent !important; padding: 0 !important; }

/* hero */
#hero { align-items: flex-end; justify-content: space-between; margin: 110px 0 26px; background: transparent;
        flex-wrap: nowrap; }
#hero > :first-child { flex: 1 1 auto; }
.hero h1 { font-size: clamp(44px, 6vw, 76px); line-height: 1.02; font-weight: 500; letter-spacing: -1.5px;
           color: var(--navy); margin: 0 0 18px; }
.hero p { font-size: 17px; color: var(--soft); max-width: 560px; margin: 0; line-height: 1.45; }
button.cta { background: var(--orange) !important; color: #fff !important; border: none !important;
             border-radius: 999px !important; padding: 12px 26px !important; font-size: 17px !important;
             font-weight: 500 !important; white-space: nowrap; align-self: flex-end; }

/* cards */
#cards { gap: 14px; background: transparent; }
.card { background: #fff !important; border-radius: 18px !important; padding: 26px 24px 20px !important;
        min-height: 230px; border: 1px solid rgba(13,52,71,.06) !important; box-shadow: none !important;
        justify-content: space-between; }
.card-dark { background: var(--navy-card) !important; }
.card-tag { display: flex; align-items: center; gap: 10px; font-size: 16px; color: var(--navy); margin-bottom: 64px; }
.card-tag .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--navy); display: inline-block; }
.card-title { font-size: 23px; font-weight: 500; color: var(--navy); margin-bottom: 8px; }
.card-text { font-size: 14px; color: var(--soft); line-height: 1.4; }
.card-dark .card-tag, .card-dark .card-title { color: #fff; }
.card-dark .card-tag .dot { background: var(--orange); }
.card-dark .card-text { color: #a9c3cf; }
button.card-link { background: transparent !important; border: none !important; box-shadow: none !important;
                   color: var(--orange) !important; padding: 0 !important; font-weight: 600 !important;
                   align-self: flex-start; }
.meta { margin-top: 18px; font-size: 13px; color: var(--soft); }

/* key page */
#keybox { justify-content: flex-end; background: transparent; }
button.key-pill { background: var(--orange) !important; color: #fff !important; border: none !important;
                  border-radius: 999px !important; padding: 8px 18px !important; font-weight: 500 !important;
                  font-size: 15px !important; flex: 0 0 auto !important; width: auto !important;
                  min-width: max-content !important; }
.key-status { border: 2px solid rgba(13,52,71,.2); border-radius: 14px; padding: 14px 16px; margin-bottom: 12px;
              line-height: 1.5; color: var(--navy); }
.key-status.ok { border-color: #1b7f3b; background: #f0fdf4; }
.key-status.warn { border-color: var(--orange); background: #fff4ee; }
.step { display: flex; align-items: center; gap: 10px; font-weight: 600; color: var(--navy); margin: 6px 0; }
.step span { width: 26px; height: 26px; border-radius: 50%; background: var(--navy); color: #fff;
             display: inline-flex; align-items: center; justify-content: center; font-size: 14px; }

/* tool pages */
.page-head { margin: 36px 0 18px; }
.page-head h2 { font-size: 42px; font-weight: 500; letter-spacing: -1px; color: var(--navy); margin: 0 0 8px; }
.page-head p { color: var(--soft); font-size: 16px; margin: 0; }
#main-tabs .block, #main-tabs .form { border-radius: 14px !important; }
#main-tabs .gr-group, .panel { background: #fff; border-radius: 18px; padding: 22px; }
#main-tabs button.primary:not(.nav-pill) { background: var(--orange) !important; border: none !important;
                                          border-radius: 999px !important; color: #fff !important; }
"""


def theme():
    import gradio as gr

    return gr.themes.Base(
        primary_hue=gr.themes.Color(c50="#fff1ea", c100="#ffdccb", c200="#ffbd9f", c300="#ff9a70", c400="#f77a45",
                                    c500="#ef5d23", c600="#d94c15", c700="#b33c10", c800="#8c300f", c900="#6b250c",
                                    c950="#3d1406"),
        neutral_hue="slate", radius_size="lg",
        font=[gr.themes.Font(n) for n in ("Space Grotesk", "DejaVu Sans", "Arial", "sans-serif")],
    ).set(body_background_fill=PAPER, block_border_width="1px", block_shadow="none",
          button_primary_background_fill=ORANGE, button_primary_background_fill_hover="#d94c15",
          button_primary_text_color="#ffffff", body_text_color=NAVY, block_title_text_color=NAVY,
          slider_color=ORANGE, checkbox_background_color_selected=ORANGE, color_accent=ORANGE)


def launch_style() -> dict:
    """Pass to Blocks.launch(): Gradio 6 takes theme, css and head at launch time."""
    return {"theme": theme(), "css": CSS, "head": HEAD}


# ---------------------------------------------------------------- UI
def build_ui(engine: Engine, defaults: Settings):
    import gradio as gr

    def do_watermark(path, n_bits, margin, candidates, max_trials, paraphrase_check, mark, token_delta, key,
                     progress=gr.Progress()):
        try:
            s = Settings(n_bits=int(n_bits), lmbd=defaults.lmbd, margin=float(margin), max_trials=int(max_trials),
                         candidates=int(candidates), temperature=defaults.temperature,
                         min_similarity=defaults.min_similarity, alpha=defaults.alpha,
                         mark=validate_mark(mark), token_delta=validate_token_delta(token_delta))
            progress(0, desc="Loading the model (first run only)")

            def on_sentence(done, total):
                progress(done / total, desc=f"Writing sentence {done} of {total}")

            r = engine.watermark(path, s, on_sentence=on_sentence, paraphrase_check=bool(paraphrase_check),
                                 key=key or None)
        except Exception as exc:  # shown to the user
            raise gr.Error(str(exc))
        files = [r["output_paths"][k] for k in ("docx", "pdf", "txt") if k in r["output_paths"]]
        report_path = Path(r["review_path"]).with_name(Path(r["review_path"]).name.replace(".review.md", ".report.json"))
        files.append(str(report_path))
        g = r["generation"]
        summary = (f"**{r['input']['sentences']} sentences rewritten** in {r['seconds']:.0f} s. "
                   f"Fallback rate {g['fallback_rate']:.0%} (sentences kept without a deliberate mark). "
                   f"Mean similarity to the original {r['fidelity']['mean_similarity']:.2f}. "
                   f"Settings: {s.n_bits} bits, margin {s.margin}. Key fingerprint `{r['key_id']}`.")
        review = Path(r["review_path"]).read_text(encoding="utf-8")
        return (headline_html(generation_marks(r), "Check of the saved watermarked file"), summary, files,
                checks_table(r["checks"]), review)

    def do_generate(prompt, title, n_sentences, n_bits, margin, compare, mark, token_delta, key,
                    progress=gr.Progress()):
        try:
            s = Settings(n_bits=int(n_bits), lmbd=defaults.lmbd, margin=float(margin), max_trials=defaults.max_trials,
                         candidates=defaults.candidates, temperature=defaults.temperature, alpha=defaults.alpha,
                         mark=validate_mark(mark), token_delta=validate_token_delta(token_delta))
            progress(0, desc="Loading the model (first run only)")

            def on_sentence(done, total):
                progress(done / total, desc=f"Writing sentence {done} of {total}")

            r = engine.generate(prompt or "", title or "", int(n_sentences), s, compare=bool(compare),
                                on_sentence=on_sentence, key=key or None)
        except Exception as exc:
            raise gr.Error(str(exc))
        paths = r["output_paths"]
        files = [paths[k] for k in ("docx", "pdf", "txt", "unwatermarked_txt", "report") if k in paths]
        g = r["generation"]
        summary = (f"**{r['sentences']} sentences** in {r['seconds']:.0f} s, "
                   f"{g['attempts_per_accepted_sentence']:.1f} candidates per sentence, fallback rate "
                   f"{g['fallback_rate']:.0%}. Settings: {s.n_bits} bits, margin {s.margin}. "
                   f"Key fingerprint `{r['key_id']}`.")
        text = r["text"]
        if r.get("unwatermarked_text"):
            text += "\n\n---\n\n**Same prompt without the watermark (control):**\n\n" + r["unwatermarked_text"]
        return headline_html(generation_marks(r), "Check of the saved document"), summary, text, files, \
            checks_table(r["checks"])

    def do_check(path, n_bits, lmbd, alpha, mode, key):
        try:
            r = engine.check(path, int(n_bits), float(lmbd), float(alpha), key=key or None, mode=mode)
        except Exception as exc:
            raise gr.Error(str(exc))
        out = Path(tempfile.mkdtemp(dir=engine.workdir)) / (Path(path).stem + ".check.json")
        out.write_text(json.dumps(r, indent=2), encoding="utf-8")
        info = (f"File SHA-256 `{r['sha256'][:16]}…` · key fingerprint `{r['key_id']}` · "
                f"{n_bits} bits, lambda {lmbd}")
        return (headline_html(r, Path(path).name), marks_table(r), best_region_html(r), info,
                sentences_html(r.get("sentences", [])), str(out))

    def do_spotify(alpha):
        try:
            reps = spotify_example(float(alpha))
        except Exception as exc:
            raise gr.Error(f"Spotify example failed: {exc}")
        rows = []
        for label, r in reps.items():
            row = marks_table(r)[0]
            rows.append([f"Document {label} ({'marked' if label == 'B' else 'unmarked'}): {row[0]}"] + row[1:])
        return (str(SPOTIFY_DIR / "document-b.docx"), "", rows, "",
                "Parth's example pair, token mark only, checked with his example key (delta 2.5). "
                "Document A is the unmarked control.")

    def do_bury(alpha):
        try:
            path, r, truth = bury_example(engine.workdir, float(alpha))
        except Exception as exc:
            raise gr.Error(f"Edit-and-bury example failed: {exc}")
        return (str(path), "", marks_table(r), best_region_html(r),
                f"Parth's pipeline reworded and shortened the marked Spotify text, then hid it on page "
                f"{truth['target_page']} of a {truth['page_count']} page PDF. The best region should land there.")

    from .keys import generate_key, key_file_name, key_file_text, key_id, parse_key_text

    def key_status(key):
        if key:
            return (f"<div class='key-status ok'><b>Using your key</b> · fingerprint <code>{key_id(key)}</code><br>"
                    "Generate, Watermark and Check all use this key.</div>")
        if engine.key_id:
            return (f"<div class='key-status'><b>Using the server key</b> · fingerprint <code>{engine.key_id}</code>"
                    "<br>Load or generate your own key to use that instead.</div>")
        return ("<div class='key-status warn'><b>No key set.</b> Generate a new key or load your key file before "
                "generating, watermarking or checking.</div>")

    def pill_label(key):
        fp = key_id(key) if key else engine.key_id
        return f"Key {fp}" if fp else "Set a key"

    def use_key(key, remember):
        # Returns: session key, browser-stored key, pill, status, file text, file name, paste box
        stored = key if remember else ""
        return key, stored, gr.Button(value=pill_label(key)), key_status(key), key_file_text(key), \
            key_file_name(key), ""

    def on_generate_key(remember):
        return use_key(generate_key(), remember)

    def on_load_file(path, remember):
        if not path:
            raise gr.Error("Choose a key file first.")
        try:
            return use_key(parse_key_text(Path(path).read_text(encoding="utf-8", errors="replace")[:4096]), remember)
        except ValueError as exc:
            raise gr.Error(str(exc))

    def on_paste(text, remember):
        try:
            return use_key(parse_key_text(text or ""), remember)
        except ValueError as exc:
            raise gr.Error(str(exc))

    def on_remember(key, remember):
        return key if (remember and key) else ""

    def on_forget():
        return "", "", gr.Button(value=pill_label("")), key_status(""), "", "", ""

    def on_load(stored):
        key = ""
        if stored:
            try:
                key = parse_key_text(stored)
            except ValueError:
                key = ""
        return key, gr.Button(value=pill_label(key)), key_status(key), (key_file_text(key) if key else ""), \
            (key_file_name(key) if key else ""), bool(key)

    pages = ["home", "generate", "watermark", "check", "about"]
    labels = {"home": "Home", "generate": "Generate", "watermark": "Watermark", "check": "Check", "about": "About"}

    with gr.Blocks(title="SemStamp document watermark", fill_width=True) as ui:
        session_key = gr.State("")
        # Remembered key, kept in this browser's local storage only when the user ticks "Remember".
        stored_key = gr.BrowserState("", storage_key="semwm_key", secret="semwm-browser-key-storage")
        with gr.Row(elem_id="topbar", equal_height=True):
            gr.HTML(LOGO_HTML, elem_id="logo", min_height=0)
            with gr.Row(elem_id="nav", scale=3):
                nav = {p: gr.Button(labels[p], variant="primary" if p == "home" else "secondary", size="sm",
                                    elem_classes=["nav-pill"], scale=0, min_width=0) for p in pages}
            with gr.Row(elem_id="keybox"):
                key_pill = gr.Button(pill_label(""), elem_classes=["key-pill"], scale=0, min_width=0)
        with gr.Tabs(elem_id="main-tabs") as tabs:
            with gr.Tab("Home", id="home"):
                with gr.Row(elem_id="hero", equal_height=False):
                    gr.HTML(HERO_HTML, min_height=0)
                    hero_btn = gr.Button("Check a document", elem_classes=["cta"], scale=0, min_width=0)
                with gr.Row(elem_id="cards", equal_height=True):
                    card_btns = {}
                    for page, (tag, title, text, dark) in CARDS.items():
                        with gr.Column(elem_classes=["card"] + (["card-dark"] if dark else []), min_width=240):
                            gr.HTML(f"<div class='card-tag'><span class='dot'></span>{tag}</div>"
                                    f"<div class='card-title'>{title}</div><div class='card-text'>{text}</div>",
                                    min_height=0)
                            card_btns[page] = gr.Button("Open  →", elem_classes=["card-link"], size="sm", scale=0,
                                                        min_width=0)
                gr.HTML(f"<div class='meta'>Generator <b>{Path(engine.model_path).name}</b> · device "
                        f"<b>{engine.device}</b> · demo settings: {defaults.n_bits} LSH bits, lambda {defaults.lmbd}, "
                        f"margin {defaults.margin}</div>", min_height=0)
            with gr.Tab("Generate with watermark", id="generate"):
                gr.HTML(page_head("Write with a watermark", "Give the model a prompt. It writes sentence by sentence and keeps only sentences whose meaning fits your key."), min_height=0)
                with gr.Row():
                    with gr.Column(scale=1):
                        gen_prompt = gr.Textbox(label="What should the model write?", lines=4,
                                                placeholder="Write a short story about a lighthouse keeper who finds a "
                                                            "message in a bottle.")
                        gen_title = gr.Textbox(label="Title (optional)")
                        gen_n = gr.Slider(6, 60, value=15, step=1, label="Number of sentences")
                        gen_compare = gr.Checkbox(value=True, label="Also write an unwatermarked version for comparison")
                        gen_token = gr.Radio(MARK_CHOICES, value=defaults.mark, label="Watermark type",
                                             info=MARK_HELP)
                        with gr.Accordion("Settings", open=False):
                            gen_bits = gr.Slider(2, 6, value=defaults.n_bits, step=1, label="LSH bits")
                            gen_margin = gr.Slider(0.0, 0.03, value=defaults.margin, step=0.005,
                                                   label="Margin (official 0.02; higher is more robust but slower)")
                            gen_delta = gr.Number(value=defaults.token_delta, minimum=TOKEN_DELTA_RANGE[0],
                                                  maximum=TOKEN_DELTA_RANGE[1], step=0.5,
                                                  label="Token strength delta (0.5 to 5; used when the token watermark is selected)")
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
                gen_btn.click(do_generate, [gen_prompt, gen_title, gen_n, gen_bits, gen_margin, gen_compare, gen_token, gen_delta, session_key],
                              [gen_verdict, gen_summary, gen_text, gen_files, gen_table], concurrency_limit=1)
            with gr.Tab("Add watermark", id="watermark"):
                gr.HTML(page_head("Watermark a document", "Upload a DOCX, PDF, TXT or Markdown file. Its prose is rewritten fact by fact; DOCX layout is kept."), min_height=0)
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
                            wm_delta = gr.Number(value=defaults.token_delta, minimum=TOKEN_DELTA_RANGE[0],
                                                 maximum=TOKEN_DELTA_RANGE[1], step=0.5,
                                                 label="Token strength delta (0.5 to 5; used when the token watermark is selected)")
                        wm_token = gr.Radio(MARK_CHOICES, value=defaults.mark, label="Watermark type",
                                            info=MARK_HELP)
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
                wm_btn.click(do_watermark, [wm_file, wm_bits, wm_margin, wm_cands, wm_trials, wm_para, wm_token, wm_delta, session_key],
                             [wm_verdict, wm_summary, wm_files, wm_table, wm_review], concurrency_limit=1)
            with gr.Tab("Check for watermark", id="check"):
                gr.HTML(page_head("Check for the watermark", "Upload any document. Every sentence is scored with your key and compared with chance."), min_height=0)
                with gr.Row():
                    with gr.Column(scale=1):
                        ck_file = gr.File(label="Document (.docx, .pdf, .txt, .md)", file_types=list(ALLOWED),
                                          type="filepath")
                        ck_mode = gr.Radio(CHECK_CHOICES, value="auto", label="Watermark to check for",
                                           info="Auto-detect tries both marks. Pick one if you know which was used.")
                        with gr.Accordion("Detection settings (must match the watermarking run)", open=False):
                            ck_bits = gr.Slider(2, 6, value=defaults.n_bits, step=1, label="LSH bits")
                            ck_lmbd = gr.Slider(0.125, 0.5, value=defaults.lmbd, step=0.125, label="Lambda (valid share)")
                            ck_alpha = gr.Dropdown([0.05, 0.01, 0.001, 0.0001], value=defaults.alpha,
                                                   label="Significance level alpha")
                        ck_btn = gr.Button("Check document", variant="primary")
                        with gr.Accordion("Examples from Parth's token watermark", open=False):
                            gr.Markdown("Both examples use his example key, so they ignore your key.")
                            ex_spotify = gr.Button("Spotify A/B pair (marked and unmarked)")
                            ex_bury = gr.Button("Edit and bury in a 30 page PDF")
                    with gr.Column(scale=2):
                        ck_verdict = gr.HTML()
                        ck_marks = gr.Dataframe(headers=["Mark", "Evidence", "p-value", "Detected"],
                                                label="Token mark, sentence mark and combined verdict", wrap=True,
                                                column_widths=["30%", "36%", "18%", "16%"])
                        ck_region = gr.HTML()
                        ck_info = gr.Markdown()
                        ck_sents = gr.HTML()
                        ck_json = gr.File(label="Full result (JSON)")
                ck_btn.click(do_check, [ck_file, ck_bits, ck_lmbd, ck_alpha, ck_mode, session_key],
                         [ck_verdict, ck_marks, ck_region, ck_info, ck_sents, ck_json],
                             concurrency_limit=4)
                ex_outputs = [ck_file, ck_verdict, ck_marks, ck_region, ck_info]
                ex_spotify.click(do_spotify, [ck_alpha], ex_outputs, concurrency_limit=1)
                ex_bury.click(do_bury, [ck_alpha], ex_outputs, concurrency_limit=1)
            with gr.Tab("Key", id="key"):
                gr.HTML(page_head("Your watermark key", "The key decides which sentences count as valid. Use the "
                                  "same key to generate, watermark and check."), min_height=0)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, elem_classes=["panel"]):
                        gr.HTML("<div class='step'><span>1</span>Create a new key</div>", min_height=0)
                        new_key_btn = gr.Button("Generate a new key", variant="primary")
                        gr.HTML("<div class='step'><span>2</span>Or load the key file you saved</div>", min_height=0)
                        key_upload = gr.File(label="Key file (.txt)", file_types=[".txt"], type="filepath")
                        key_paste = gr.Textbox(label="Or paste a key", type="password", max_lines=1)
                        paste_btn = gr.Button("Use pasted key", variant="secondary")
                        remember = gr.Checkbox(value=False, label="Remember this key on this device (stored in this "
                                                                  "browser)")
                        forget_btn = gr.Button("Forget the key on this device", variant="secondary", size="sm")
                    with gr.Column(scale=1, elem_classes=["panel"]):
                        key_state_html = gr.HTML(key_status(""), min_height=0)
                        download_btn = gr.Button("Download key file", variant="primary")
                        key_file_box = gr.Textbox(visible=False)
                        key_name_box = gr.Textbox(visible=False)
                        gr.Markdown(KEY_HELP)
            with gr.Tab("How it works", id="about"):
                gr.HTML(page_head("How it works", "SemStamp hides the watermark in the meaning of sentences."), min_height=0)
                gr.Markdown(ABOUT, elem_classes=["panel"])

        def go(page):
            return [gr.Tabs(selected=page)] + [gr.Button(variant="primary" if p == page else "secondary") for p in pages]

        outs = [tabs] + [nav[p] for p in pages]
        for p in pages:
            nav[p].click(lambda p=p: go(p), None, outs, queue=False)
        for p, btn in card_btns.items():
            btn.click(lambda p=p: go(p), None, outs, queue=False)
        hero_btn.click(lambda: go("check"), None, outs, queue=False)
        key_pill.click(lambda: go("key"), None, outs, queue=False)

        key_outs = [session_key, stored_key, key_pill, key_state_html, key_file_box, key_name_box, key_paste]
        new_key_btn.click(on_generate_key, [remember], key_outs, queue=False).then(
            None, [key_file_box, key_name_box], None, js=DOWNLOAD_JS)
        key_upload.upload(on_load_file, [key_upload, remember], key_outs, queue=False)
        paste_btn.click(on_paste, [key_paste, remember], key_outs, queue=False)
        remember.change(on_remember, [session_key, remember], [stored_key], queue=False)
        forget_btn.click(on_forget, None, key_outs, queue=False).then(lambda: False, None, [remember], queue=False)
        download_btn.click(None, [key_file_box, key_name_box], None, js=DOWNLOAD_JS)
        ui.load(on_load, [stored_key], [session_key, key_pill, key_state_html, key_file_box, key_name_box, remember],
                queue=False)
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

**Choosing the watermark.** Generate and Add watermark let you pick SemStamp only, token only or both. Token
only skips the sentence selection, so it is faster. Check can auto-detect or test for one chosen watermark.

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

    server_key = load_key(args.key_file, required=False)
    if not server_key:
        print("No SEMWM_KEY or --key-file: users set their own key on the Key page.", flush=True)
    engine = Engine(server_key, device=args.device, model_path=args.model)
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
                                                 **launch_style(),
                                                 auth=auth, max_file_size=f"{MAX_MB}mb",
                                                 allowed_paths=[str(engine.workdir)])


if __name__ == "__main__":
    main()
