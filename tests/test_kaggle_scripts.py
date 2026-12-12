import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kaggle_watermark as kw  # noqa: E402


def test_metadata_is_private_gpu_and_links_dataset():
    k = kw.kernel_metadata("alice")
    assert k["id"] == "alice/semwm-watermark" and k["is_private"] and k["enable_gpu"] and k["enable_internet"]
    assert k["dataset_sources"] == ["alice/semwm-input"]
    assert kw.dataset_metadata("alice")["id"] == "alice/semwm-input"


def test_build_dirs(tmp_path):
    a = tmp_path / "a.docx"; a.write_bytes(b"x")
    b = tmp_path / "b.md"; b.write_text("# t")
    data, kernel = kw.build_dirs([a, b], {"margin": 0.01}, "alice", tmp_path / "w")
    assert sorted(p.name for p in data.iterdir()) == ["a.docx", "b.md", "dataset-metadata.json", "semwm_settings.json"]
    assert json.loads((data / "semwm_settings.json").read_text()) == {"margin": 0.01}
    assert (kernel / "watermark_document_kernel.py").exists() and (kernel / "kernel-metadata.json").exists()


def test_build_dirs_rejects_bad_input(tmp_path):
    bad = tmp_path / "x.rtf"; bad.write_text("x")
    with pytest.raises(ValueError):
        kw.build_dirs([bad], {}, "alice", tmp_path / "w")
    a = tmp_path / "one" / "a.md"; a.parent.mkdir(); a.write_text("x")
    b = tmp_path / "two" / "a.md"; b.parent.mkdir(); b.write_text("y")
    with pytest.raises(ValueError):
        kw.build_dirs([a, b], {}, "alice", tmp_path / "w2")


def test_parse_settings():
    assert kw.parse_settings(["margin=0.01", "model=Qwen/Qwen2.5-1.5B-Instruct", "paraphrase_check=false"]) == {
        "margin": 0.01, "model": "Qwen/Qwen2.5-1.5B-Instruct", "paraphrase_check": False}
    with pytest.raises(ValueError):
        kw.parse_settings(["nonsense"])


def test_kernel_script_compiles_and_defaults_match_cli():
    src = (Path(kw.KERNEL_FILE)).read_text()
    compile(src, "kernel", "exec")
    ns = {}
    exec(src.split("def sh(")[0], ns)
    assert ns["DEFAULTS"]["margin"] == 0.02 and ns["DEFAULTS"]["max_trials"] == 100
    assert ns["BRANCH"] == "semstamp-app"


def test_pools_job_uses_its_own_dataset_and_kernel(tmp_path):
    k = kw.kernel_metadata("alice", "pools")
    assert k["id"] == "alice/semwm-pools" and k["code_file"] == "stage_a_pools_kernel.py"
    assert k["dataset_sources"] == ["alice/semwm-pools-input"] and k["enable_gpu"]
    a = tmp_path / "a.md"; a.write_text("x")
    _, kernel = kw.build_dirs([a], {}, "alice", tmp_path / "w", "pools")
    assert (kernel / "stage_a_pools_kernel.py").exists()


def test_pools_kernel_compiles_and_needs_no_key():
    src = kw.JOBS["pools"][0].read_text()
    compile(src, "pools kernel", "exec")
    assert "SEMWM_KEY" not in src and "semstamp-app" in src


def test_ensure_pushed_blocks_unpushed_commits(monkeypatch):
    monkeypatch.setattr(kw, "local_commit", lambda: "a" * 40)
    monkeypatch.setattr(kw, "remote_commit", lambda *a, **k: "b" * 40)
    with pytest.raises(SystemExit) as e:
        kw.ensure_pushed()
    assert "push first" in str(e.value)
    monkeypatch.setattr(kw, "remote_commit", lambda *a, **k: "a" * 40)
    assert kw.ensure_pushed() == "a" * 40
    monkeypatch.setattr(kw, "remote_commit", lambda *a, **k: None)
    with pytest.raises(SystemExit):
        kw.ensure_pushed()


@pytest.mark.parametrize("job", ["pools", "watermark"])
def test_kernels_pin_the_commit_and_check_required_code(job):
    src = kw.JOBS[job][0].read_text()
    assert 'settings.get("commit")' in src and "def checkout(" in src
    required = "pools.py" if job == "pools" else "grounded.py"
    assert required in src
    # The kernel reads settings before cloning, so the pinned commit is known in time.
    assert src.index("settings.update(") < src.index("checkout(REPO")
