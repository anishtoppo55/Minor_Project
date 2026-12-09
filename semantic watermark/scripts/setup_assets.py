"""Download everything the study needs that is not stored in git.

    python "semantic watermark/scripts/setup_assets.py"

Puts models in <repo>/models/ and clones the official SemStamp repository
(pinned commit, used for its k-means centroids and as a reference) into
"semantic watermark/official/SemStamp". Safe to rerun; existing items are skipped.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

SEM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SEM_ROOT.parent
MODELS = REPO_ROOT / "models"
OFFICIAL = SEM_ROOT / "official" / "SemStamp"
OFFICIAL_URL = "https://github.com/abehou/SemStamp.git"
OFFICIAL_COMMIT = "97db73d"

HF_MODELS = {
    "Qwen2.5-0.5B-Instruct": ("Qwen/Qwen2.5-0.5B-Instruct", ["*.json", "*.safetensors", "*.txt"]),
    "SemStamp-c4-sbert": ("AbeHou/SemStamp-c4-sbert", None),
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2",
                         ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"]),
}


def download_models() -> None:
    from huggingface_hub import snapshot_download

    for folder, (repo, patterns) in HF_MODELS.items():
        target = MODELS / folder
        if (target / "config.json").exists():
            print(f"ok   {folder}")
            continue
        print(f"get  {repo} -> {target}", flush=True)
        snapshot_download(repo, local_dir=str(target), allow_patterns=patterns)


def download_nltk() -> None:
    import nltk

    target = MODELS / "nltk_data"
    target.mkdir(parents=True, exist_ok=True)
    # NLTK refuses data directories that others can write to.
    target.chmod(target.stat().st_mode & ~(stat.S_IWGRP | stat.S_IWOTH))
    os.environ["NLTK_DATA"] = str(target)
    for res in ("punkt", "punkt_tab", "wordnet", "omw-1.4"):
        print(f"nltk {res}: {nltk.download(res, download_dir=str(target), quiet=True)}")


def clone_official() -> None:
    if (OFFICIAL / "centroids" / "c4-cluster_8_centers.pt").exists():
        print(f"ok   official SemStamp at {OFFICIAL}")
        return
    OFFICIAL.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "-q", OFFICIAL_URL, str(OFFICIAL)], check=True)
    subprocess.run(["git", "-C", str(OFFICIAL), "checkout", "-q", OFFICIAL_COMMIT], check=True)
    print(f"got  official SemStamp {OFFICIAL_COMMIT}")


if __name__ == "__main__":
    download_models()
    download_nltk()
    clone_official()
