"""Kaggle GPU job: watermark every document in the attached input dataset with SemStamp.

Pushed by scripts/kaggle_watermark.py, or run by hand as a Kaggle script/notebook.

Needs (Kaggle notebook settings):
  * Accelerator: GPU (T4 or P100), Internet: on
  * Add-ons -> Secrets: a secret named SEMWM_KEY, attached to this notebook
  * An input dataset holding .docx/.pdf/.txt/.md files, and optionally semwm_settings.json

Writes to /kaggle/working/out/: watermarked DOCX/PDF/TXT, a report and a review file per
document, and summary.json. Code and models live in /tmp so they do not become notebook output.
"""

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/anishtoppo55/Minor_Project.git"
BRANCH = "parth-v2"
WORK = Path("/tmp/semwm")
OUT = Path("/kaggle/working/out")
DEFAULTS = {"model": "Qwen/Qwen2.5-3B-Instruct", "n_bits": 3, "lmbd": 0.25, "margin": 0.02, "max_trials": 100, "candidates": 16,
            "temperature": 0.9, "min_similarity": 0.6, "alpha": 0.01, "paraphrase_check": True}


def checkout(repo: str, branch: str, work: Path, commit: str | None, required: str) -> None:
    """Clone the branch, check out the pinned commit, and stop early if `required` is missing."""
    if not work.exists():
        sh(["git", "clone", "-q", "-b", branch, repo, str(work)])
    if commit:
        if subprocess.run(["git", "-C", str(work), "checkout", "-q", commit]).returncode != 0:
            sys.exit(f"Commit {commit[:7]} is not on GitHub {branch}. Push it (git push origin {branch}) and resubmit.")
    head = subprocess.run(["git", "-C", str(work), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    print(f"code at commit {head.stdout.strip()}", flush=True)
    if not (work / required).exists():
        sys.exit(f"{required} is missing at this commit: the code on GitHub is older than this job. "
                 f"Push your branch (git push origin {branch}) and resubmit.")


def sh(cmd, **kw):
    print("+", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    subprocess.run(cmd, check=True, **kw)


def get_key() -> str:
    key = os.environ.get("SEMWM_KEY", "")
    if not key:
        try:
            from kaggle_secrets import UserSecretsClient

            key = UserSecretsClient().get_secret("SEMWM_KEY") or ""
        except Exception as exc:  # secret missing or not attached
            print(f"Could not read the SEMWM_KEY secret: {exc}", flush=True)
    if len(key) < 12:
        sys.exit("No SEMWM_KEY secret. In the notebook editor open Add-ons -> Secrets, add SEMWM_KEY "
                 "(at least 12 characters, the same key you use locally to verify) and attach it, then rerun.")
    return key


def main() -> None:
    key = get_key()  # fail fast, before downloading anything
    files = sorted(f for ext in ("docx", "pdf", "txt", "md")
                   for f in glob.glob(f"/kaggle/input/**/*.{ext}", recursive=True))
    if not files:
        sys.exit("No .docx, .pdf, .txt or .md files found under /kaggle/input. Attach the input dataset.")
    settings = dict(DEFAULTS)
    for f in glob.glob("/kaggle/input/**/semwm_settings.json", recursive=True):
        settings.update(json.loads(Path(f).read_text()))
    print("settings:", json.dumps(settings), flush=True)
    print("documents:", *[Path(f).name for f in files], sep="\n  ", flush=True)

    checkout(REPO, BRANCH, WORK, settings.get("commit"), "semantic watermark/src/semwm/rewrite/grounded.py")
    sem = WORK / "semantic watermark"
    sh([sys.executable, "-m", "pip", "install", "-q", "transformers==5.5.4", "sentence-transformers==6.3.0",
        "nltk", "scikit-learn", "python-docx", "pypdf", "reportlab"])
    sh([sys.executable, str(sem / "scripts" / "setup_assets.py"), "--generator", settings["model"], "--skip-official"])
    if subprocess.run(["which", "pdftotext"], capture_output=True).returncode != 0:
        subprocess.run("apt-get -qq install -y poppler-utils > /dev/null", shell=True)  # PDF text check

    env = dict(os.environ, PYTHONPATH=str(sem / "src"), HF_HUB_OFFLINE="1", SEMWM_KEY=key,
               TOKENIZERS_PARALLELISM="false")
    cmd = [sys.executable, "-u", "-m", "semwm.rewrite", "watermark", *files, "--out-dir", str(OUT),
           "--model", str(WORK / "models" / settings["model"].split("/")[-1]), "--device", "cuda",
           "--n-bits", str(settings["n_bits"]), "--lmbd", str(settings["lmbd"]),
           "--margin", str(settings["margin"]), "--max-trials", str(settings["max_trials"]),
           "--candidates", str(settings["candidates"]), "--temperature", str(settings["temperature"]),
           "--min-similarity", str(settings["min_similarity"]), "--alpha", str(settings["alpha"])]
    if settings.get("paraphrase_check"):
        cmd.append("--paraphrase-check")
    sh(cmd, env=env, cwd=str(sem))
    (OUT / "settings.json").write_text(json.dumps(settings, indent=2))
    print(Path(OUT / "summary.json").read_text())


if __name__ == "__main__":
    main()
