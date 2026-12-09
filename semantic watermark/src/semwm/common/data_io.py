"""JSONL / CSV helpers. Raw generations are JSONL, tables are CSV."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Iterator


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def run_header(**extra) -> dict:
    """Reproducibility record (secret keys are never written)."""
    import platform

    info = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(),
            "platform": platform.platform()}
    try:
        import torch, transformers, sentence_transformers

        info.update(torch=torch.__version__, transformers=transformers.__version__,
                    sentence_transformers=sentence_transformers.__version__,
                    device="cuda" if torch.cuda.is_available() else "cpu")
    except Exception:  # pragma: no cover - only affects the metadata
        pass
    info.update(extra)
    return info
