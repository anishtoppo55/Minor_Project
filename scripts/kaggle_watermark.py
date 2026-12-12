"""Watermark documents on a Kaggle GPU from your own machine, then verify them locally.

    python scripts/kaggle_watermark.py submit report.docx notes.pdf --wait
    python scripts/kaggle_watermark.py status
    python scripts/kaggle_watermark.py download

    python scripts/kaggle_watermark.py submit examples/sweep/* --job pools --wait   # sweep Stage A

Jobs:
  watermark  kaggle/watermark_document_kernel.py  watermark documents (needs the SEMWM_KEY secret)
  pools      kaggle/stage_a_pools_kernel.py       collect candidate pools for the parameter sweep (no key)

`submit` uploads the files as a private Kaggle dataset, pushes
kaggle/watermark_document_kernel.py as a private GPU notebook that uses it, and
with --wait polls until it ends, downloads the outputs and verifies them here.

Requirements:
  * `pip install kaggle` and an API token in ~/.kaggle/kaggle.json (Kaggle -> Settings -> API).
  * The same secret key on both sides: SEMWM_KEY in your environment here, and a Kaggle
    secret named SEMWM_KEY attached to the notebook. The first run stops with a message
    until you attach it: open the notebook on kaggle.com, Add-ons -> Secrets, attach, run again.
  * --dry-run prints the files and commands without contacting Kaggle.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SEM_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = (".docx", ".pdf", ".txt", ".md")
JOBS = {  # job -> (kernel file, dataset slug, kernel slug)
    "watermark": (SEM_ROOT / "kaggle" / "watermark_document_kernel.py", "semwm-input", "semwm-watermark"),
    "pools": (SEM_ROOT / "kaggle" / "stage_a_pools_kernel.py", "semwm-pools-input", "semwm-pools"),
}
KERNEL_FILE, DATASET_SLUG, KERNEL_SLUG = JOBS["watermark"]


def kaggle_username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    cfg = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if not cfg.exists():
        sys.exit(f"No Kaggle API token at {cfg}. Create one on kaggle.com -> Settings -> API -> Create New Token.")
    return json.loads(cfg.read_text())["username"]


def dataset_metadata(user: str, job: str = "watermark") -> dict:
    slug = JOBS[job][1]
    return {"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]}


def kernel_metadata(user: str, job: str = "watermark") -> dict:
    kernel_file, ds, slug = JOBS[job]
    return {"id": f"{user}/{slug}", "title": slug, "code_file": kernel_file.name,
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_internet": True, "dataset_sources": [f"{user}/{ds}"],
            "competition_sources": [], "kernel_sources": []}


def build_dirs(files: list[Path], settings: dict, user: str, root: Path, job: str = "watermark") -> tuple[Path, Path]:
    """Folders that `kaggle datasets create/version` and `kaggle kernels push` upload."""
    data_dir, kernel_dir = root / "dataset", root / "kernel"
    data_dir.mkdir(parents=True)
    kernel_dir.mkdir(parents=True)
    names = set()
    for f in files:
        if f.suffix.lower() not in SUPPORTED:
            raise ValueError(f"{f.name}: unsupported format (use {', '.join(SUPPORTED)})")
        if f.name in names:
            raise ValueError(f"two input files are both called {f.name}")
        names.add(f.name)
        shutil.copy2(f, data_dir / f.name)
    if settings:
        (data_dir / "semwm_settings.json").write_text(json.dumps(settings, indent=2))
    kernel_file = JOBS[job][0]
    (data_dir / "dataset-metadata.json").write_text(json.dumps(dataset_metadata(user, job), indent=2))
    shutil.copy2(kernel_file, kernel_dir / kernel_file.name)
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(user, job), indent=2))
    return data_dir, kernel_dir


REPO_URL = "https://github.com/anishtoppo55/Minor_Project.git"
BRANCH = "semstamp-app"


def local_commit() -> str:
    return subprocess.run(["git", "-C", str(SEM_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def remote_commit(url: str = REPO_URL, branch: str = BRANCH) -> str | None:
    proc = subprocess.run(["git", "ls-remote", url, f"refs/heads/{branch}"], capture_output=True, text=True, timeout=60)
    return proc.stdout.split()[0] if proc.returncode == 0 and proc.stdout.strip() else None


def ensure_pushed() -> str:
    """The Kaggle job clones GitHub, so the local commit must be there. Returns the commit to pin."""
    local, remote = local_commit(), remote_commit()
    dirty = subprocess.run(["git", "-C", str(SEM_ROOT), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if remote is None:
        sys.exit(f"Could not read {BRANCH} from {REPO_URL}. Push it first: git push -u origin {BRANCH}")
    if remote != local:
        sys.exit(f"GitHub {BRANCH} is at {remote[:7]} but your checkout is at {local[:7]}. The Kaggle job clones "
                 f"GitHub, so push first:  git push origin {BRANCH}")
    if dirty:
        print("Note: you have uncommitted changes; Kaggle runs the pushed commit, not your working copy.")
    return local


def parse_settings(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        k, _, v = pair.partition("=")
        if not _:
            raise ValueError(f"--set expects key=value, got {pair!r}")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def run(cmd: list[str], dry: bool, check: bool = True) -> subprocess.CompletedProcess | None:
    print("+", " ".join(cmd), flush=True)
    if dry:
        return None
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def dataset_exists(user: str, job: str = "watermark") -> bool:
    proc = subprocess.run(["kaggle", "datasets", "status", f"{user}/{JOBS[job][1]}"], capture_output=True, text=True)
    return proc.returncode == 0 and "ready" in proc.stdout.lower()


def wait_dataset_ready(user: str, job: str = "watermark", timeout: int = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if dataset_exists(user, job):
            return
        time.sleep(10)
    sys.exit("Dataset did not become ready in time; check kaggle.com and run `submit` again.")


def kernel_status(user: str, job: str = "watermark") -> str:
    proc = subprocess.run(["kaggle", "kernels", "status", f"{user}/{JOBS[job][2]}"], capture_output=True, text=True)
    text = (proc.stdout + proc.stderr).lower()
    for state in ("complete", "error", "cancel", "running", "queued"):
        if state in text:
            return state
    return text.strip() or "unknown"


def cmd_submit(args) -> None:
    files = [Path(f).resolve() for f in args.files]
    for f in files:
        if not f.exists():
            sys.exit(f"{f} not found")
    if not args.dry_run and not shutil.which("kaggle"):
        sys.exit("The kaggle command is not installed: pip install kaggle")
    user = args.user or kaggle_username()
    job = args.job
    settings = parse_settings(args.set)
    if not args.dry_run and not args.allow_unpushed:
        settings["commit"] = ensure_pushed()
        print(f"Kaggle will run commit {settings['commit'][:7]}")
    with tempfile.TemporaryDirectory() as tmp:
        data_dir, kernel_dir = build_dirs(files, settings, user, Path(tmp), job)
        print(f"dataset {user}/{JOBS[job][1]}: {', '.join(p.name for p in data_dir.iterdir())}")
        if not args.dry_run and dataset_exists(user, job):
            run(["kaggle", "datasets", "version", "-p", str(data_dir), "-m", "semwm input", "--dir-mode", "zip"], False)
        else:
            run(["kaggle", "datasets", "create", "-p", str(data_dir), "--dir-mode", "zip"], args.dry_run)
        if not args.dry_run:
            wait_dataset_ready(user, job)
        run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], args.dry_run)
    print(f"Notebook: https://www.kaggle.com/code/{user}/{JOBS[job][2]}")
    if args.wait and not args.dry_run:
        wait_and_download(user, Path(args.out or default_out(job)), args.poll, job)


def default_out(job: str) -> str:
    return "kaggle_output" if job == "watermark" else "kaggle_output_pools"


def wait_and_download(user: str, out: Path, poll: int, job: str = "watermark") -> None:
    t0 = time.time()
    time.sleep(30)
    while True:
        state = kernel_status(user, job)
        print(f"[{time.time() - t0:5.0f}s] {state}", flush=True)
        if state in ("complete", "error", "cancel"):
            break
        time.sleep(poll)
    download(user, out, job)
    if state != "complete":
        sys.exit(f"Kaggle run ended with status {state!r}; see the log in {out} or on kaggle.com.")
    finish(out, job)


def download(user: str, out: Path, job: str = "watermark") -> None:
    out.mkdir(parents=True, exist_ok=True)
    run(["kaggle", "kernels", "output", f"{user}/{JOBS[job][2]}", "-p", str(out)], False, check=False)
    print(f"downloaded to {out}")


def finish(out: Path, job: str) -> None:
    if job == "watermark":
        verify(out)
        return
    zips = sorted(out.rglob("semwm_pools.zip"))
    if not zips:
        print("semwm_pools.zip is missing from the download; check the notebook log.")
        return
    target = out / "pools"
    shutil.unpack_archive(str(zips[0]), str(target))
    print(f"pools unpacked to {target}")
    summary = target / "summary.jsonl"
    if summary.exists():
        for line in summary.read_text().splitlines():
            r = json.loads(line)
            print(f"  {r['file']:32s} {r['facts']} facts, {r['candidates']} candidates, "
                  f"{r['pass_text_filters']} pass filters, regions/fact at margin 0.02: {r['regions_per_fact@margin0.02']}")


def verify(out: Path) -> None:
    docs = sorted(out.rglob("*.watermarked.docx"))
    if not docs:
        print("No watermarked documents in the download.")
        return
    if not os.environ.get("SEMWM_KEY"):
        print("Set SEMWM_KEY to verify locally:  python -m semwm.rewrite verify " + " ".join(map(str, docs)))
        return
    env = dict(os.environ, PYTHONPATH=str(SEM_ROOT / "src"))
    subprocess.run([sys.executable, "-m", "semwm.rewrite", "verify", *map(str, docs), "--roundtrip", "pdf", "--json"],
                   env=env, check=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("files", nargs="+")
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a setting, e.g. --set margin=0.01 --set model=Qwen/Qwen2.5-1.5B-Instruct")
    s.add_argument("--wait", action="store_true", help="wait for the run, download and verify")
    s.add_argument("--job", choices=list(JOBS), default="watermark")
    s.add_argument("--out", help="download folder (default kaggle_output or kaggle_output_pools)")
    s.add_argument("--poll", type=int, default=60)
    s.add_argument("--user")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--allow-unpushed", action="store_true",
                   help="skip the check that your commit is on GitHub (Kaggle then runs the branch head)")
    st = sub.add_parser("status")
    st.add_argument("--job", choices=list(JOBS), default="watermark")
    st.add_argument("--user")
    d = sub.add_parser("download")
    d.add_argument("--job", choices=list(JOBS), default="watermark")
    d.add_argument("--out")
    d.add_argument("--user")
    args = p.parse_args()
    if args.cmd == "submit":
        cmd_submit(args)
    elif args.cmd == "status":
        print(kernel_status(args.user or kaggle_username(), args.job))
    else:
        out = Path(args.out or default_out(args.job))
        download(args.user or kaggle_username(), out, args.job)
        finish(out, args.job)


if __name__ == "__main__":
    main()
