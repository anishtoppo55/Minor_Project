"""Kaggle GPU job, sweep Stage A: collect candidate pools for every document in the input dataset.

Pushed by `scripts/kaggle_watermark.py submit --job pools`, or run by hand as a Kaggle script.
Needs a GPU and Internet. No secret key is needed: selection happens later, offline (Stage B).

Uses every visible GPU (T4 x2 runs two shards in parallel). Writes /kaggle/working/semwm_pools.zip
(pools, per-shard logs, summary.jsonl) and nothing else large, so the download stays small.
Optional settings file in the dataset: semwm_settings.json, e.g.
    {"model": "Qwen/Qwen2.5-3B-Instruct", "schedule": "0.7:64,0.9:128,1.1:64", "batch": 64}
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = "https://github.com/anishtoppo55/Minor_Project.git"
BRANCH = "parth-v2"
WORK = Path("/tmp/semwm")
POOLS = Path("/tmp/semwm_pools")
OUT = Path("/kaggle/working")
DEFAULTS = {"model": "Qwen/Qwen2.5-3B-Instruct", "schedule": "0.7:64,0.9:128,1.1:64", "batch": 64}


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
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def gpu_count() -> int:
    proc = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return max(1, len([l for l in proc.stdout.splitlines() if l.startswith("GPU")]))


def main() -> None:
    files = sorted(f for ext in ("docx", "pdf", "txt", "md")
                   for f in glob.glob(f"/kaggle/input/**/*.{ext}", recursive=True))
    if not files:
        sys.exit("No .docx, .pdf, .txt or .md files under /kaggle/input. Attach the input dataset.")
    settings = dict(DEFAULTS)
    for f in glob.glob("/kaggle/input/**/semwm_settings.json", recursive=True):
        settings.update(json.loads(Path(f).read_text()))
    print("settings:", json.dumps(settings), "\ndocuments:", *[Path(f).name for f in files], sep="\n  ", flush=True)

    checkout(REPO, BRANCH, WORK, settings.get("commit"), "semantic watermark/src/semwm/rewrite/pools.py")
    sem = WORK / "semantic watermark"
    sh([sys.executable, "-m", "pip", "install", "-q", "transformers==5.5.4", "sentence-transformers==6.3.0",
        "nltk", "scikit-learn", "python-docx", "pypdf", "reportlab"])
    sh([sys.executable, str(sem / "scripts" / "setup_assets.py"), "--generator", settings["model"], "--skip-official"])
    if subprocess.run(["which", "pdftotext"], capture_output=True).returncode != 0:
        subprocess.run("apt-get -qq install -y poppler-utils > /dev/null", shell=True)  # PDF inputs

    POOLS.mkdir(parents=True, exist_ok=True)
    n = gpu_count()
    model_dir = str(WORK / "models" / settings["model"].split("/")[-1])
    base_env = dict(os.environ, PYTHONPATH=str(sem / "src"), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    procs = []
    t0 = time.time()
    for i in range(n):
        log = open(POOLS / f"log_shard{i}.txt", "w")
        cmd = [sys.executable, "-u", "-m", "semwm.rewrite.pools", "collect", *files, "--out-dir", str(POOLS),
               "--model", model_dir, "--device", "cuda", "--schedule", settings["schedule"],
               "--batch", str(settings["batch"]), "--shard", f"{i}/{n}"]
        print(f"shard {i}/{n}:", " ".join(cmd[3:6]), "...", flush=True)
        procs.append((subprocess.Popen(cmd, env=dict(base_env, CUDA_VISIBLE_DEVICES=str(i)), cwd=str(sem),
                                       stdout=log, stderr=subprocess.STDOUT), log, i))
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(120)
        done = len(list(POOLS.glob("*.pool.npz")))
        print(f"[{time.time() - t0:6.0f}s] {done}/{len(files)} documents collected", flush=True)
    failed = [i for p, log, i in procs if (log.close() or p.returncode) != 0]
    for i in range(n):
        print(f"--- shard {i} log tail ---\n" + "".join(open(POOLS / f"log_shard{i}.txt").readlines()[-15:]))

    with open(POOLS / "summary.jsonl", "w") as f:
        subprocess.run([sys.executable, "-m", "semwm.rewrite.pools", "summary", str(POOLS)], env=base_env,
                       cwd=str(sem), stdout=f, check=False)
    (POOLS / "settings.json").write_text(json.dumps({**settings, "gpus": n, "seconds": time.time() - t0}, indent=2))
    print(open(POOLS / "summary.jsonl").read())
    shutil.make_archive(str(OUT / "semwm_pools"), "zip", POOLS)
    print(f"wrote {OUT / 'semwm_pools.zip'} ({(OUT / 'semwm_pools.zip').stat().st_size / 1e6:.0f} MB)")
    if failed:
        sys.exit(f"shards {failed} failed; see their logs inside the zip")


if __name__ == "__main__":
    main()
