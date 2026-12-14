import importlib.util
import json
import math
from argparse import Namespace
from pathlib import Path

import pytest

from semwm.evaluation import multirun as MR

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_hybrid_eval.py"


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location("run_hybrid_eval", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p_to_score_is_monotone_and_finite_at_zero():
    assert MR.p_to_score(0.1) == pytest.approx(1.0)
    assert MR.p_to_score(1e-6) > MR.p_to_score(1e-3)
    assert math.isfinite(MR.p_to_score(0.0))


def test_detection_rate_counts_wilson_and_cluster_interval():
    ps = [0.001] * 8 + [0.5] * 2 + [None]
    groups = list("aabbccddee") + ["z"]
    d = MR.detection_rate(ps, groups, 0.01, n_boot=300)
    assert (d["hits"], d["n"], d["n_groups"]) == (8, 10, 5)
    assert d["rate"] == pytest.approx(0.8)
    assert d["wilson_low"] < 0.8 < d["wilson_high"]
    assert d["boot_low"] <= 0.8 <= d["boot_high"]


def test_cluster_interval_is_wider_than_wilson_when_documents_differ():
    # Each document is all hits or all misses: rows are fully correlated.
    ps = [0.0] * 20 + [1.0] * 20
    groups = [f"hit{i}" for i in range(4) for _ in range(5)] + [f"miss{i}" for i in range(4) for _ in range(5)]
    d = MR.detection_rate(ps, groups, 0.01, n_boot=500)
    assert d["boot_high"] - d["boot_low"] > d["wilson_high"] - d["wilson_low"]


def test_detection_rate_few_groups_falls_back_to_wilson():
    d = MR.detection_rate([0.001, 0.5], ["a", "b"], 0.01)
    assert math.isnan(d["boot_low"])
    assert "[" in MR.fmt_rate(d)
    assert MR.fmt_rate(MR.detection_rate([], [], 0.01)) == "n/a"


def test_separation_auc_and_tpr_at_fpr():
    neg = [0.9, 0.7, 0.5, 0.3] * 25  # 100 negatives, none significant
    pos = [1e-6] * 9 + [0.4]
    s = MR.separation(pos, neg, fprs=(0.05, 0.01))
    assert s["auc"] == pytest.approx(0.975)  # nine clear wins, one beats three of four negative levels
    assert s["at_fpr"][0.05]["tpr"] == pytest.approx(0.9)
    assert s["at_fpr"][0.01]["resolvable"] is True
    small = MR.separation(pos, neg[:10], fprs=(0.01,))
    assert small["at_fpr"][0.01]["resolvable"] is False


def test_separation_empty_inputs():
    s = MR.separation([], [0.5])
    assert math.isnan(s["auc"]) and math.isnan(s["at_fpr"][0.01]["tpr"])


def test_shards_partition_the_work(harness):
    args = Namespace(docs=None, reps=3, shard="0/1")
    everything = harness.units(args)
    parts = []
    for i in range(2):
        args.shard = f"{i}/2"
        parts.append(harness.units(args))
    assert sorted(map(str, parts[0] + parts[1])) == sorted(map(str, everything))
    assert not set(map(str, parts[0])) & set(map(str, parts[1]))
    assert len(everything) == 3 * len(harness.doc_list())
    with pytest.raises(SystemExit):
        harness.parse_shard("2/2")


def test_keys_and_paths_keep_the_original_layout_for_rep_zero(harness):
    args = Namespace(work="/w")
    doc = harness.doc_list()[0]
    assert harness.key_for(0) == harness.KEY
    assert harness.key_for(1) != harness.key_for(2) != harness.KEY
    assert harness.out_dir_for(args, doc, "both") == Path("/w") / doc.stem / "both"
    assert harness.out_dir_for(args, doc, "both", 2) == Path("/w/rep02") / doc.stem / "both"
    assert harness.cache_key(doc, "both", 0) == f"{doc.stem}/both"
    assert harness.cache_key(doc, "both", 2) == f"{doc.stem}/both/r2"
    assert harness.cache_name(Namespace(shard="1/2")) == "eval_cache.shard1of2.json"


def _fake_result(doc, mode, rep, p_attack, p_neg):
    cell = lambda p: {"p_token": p, "p_sentence": p, "p_combined": p, "p_combined_both_marks": p}
    return {"doc": doc, "mode": mode, "rep": rep, "model": "fake", "sentences": 10, "seconds": 5.0,
            "generation": {"attempts_per_accepted_sentence": 2.0, "fallback_rate": 0.0},
            "attacks": {a: cell(p_attack) for a in ["none", "pdf"]}, "original": cell(p_neg),
            "wrong_key": [cell(p_neg) for _ in range(10)], "perplexity": 10.0, "perplexity_source": 9.0}


def test_report_merges_shard_caches(harness, tmp_path):
    for shard, (rep, doc) in enumerate([(0, "d1"), (1, "d2")]):
        cache = {f"{doc}/{m}" + (f"/r{rep}" if rep else ""): _fake_result(doc, m, rep, 1e-8, 0.6) for m in harness.MODES}
        cache[f"_normals_r{rep}" if rep else "_normals"] = {"p_token": [0.5, 0.7]}
        (tmp_path / f"eval_cache.shard{shard}of2.json").write_text(json.dumps(cache))
    merged = harness.load_caches(tmp_path)
    assert len([k for k in merged if not k.startswith("_")]) == 6
    harness.ATTACKS, saved = ["none", "pdf"], harness.ATTACKS
    try:
        harness.cmd_report(Namespace(out=str(tmp_path), caveat=["test"], bootstrap=50))
    finally:
        harness.ATTACKS = saved
    text = (tmp_path / "RESULTS.md").read_text()
    assert "Repetitions: 2" in text and "AUC" in text and "100% (2/2)" in text
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["calibrated"]["none"]["both"]["auc"] == 1.0
    assert metrics["false_positive"]["Wrong key, own test (10 keys)"]["both"]["hits"] == 0
    assert (tmp_path / "detection_table.csv").exists()


@pytest.mark.parametrize("path", ["kaggle/semwm_eval_kaggle.ipynb", "colab/semwm_eval_colab.ipynb"])
def test_evaluation_notebooks_compile_and_call_the_harness(path):
    nb = json.loads((SCRIPT.parents[1] / path).read_text(encoding="utf-8"))
    code = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            lines = "".join(cell["source"]).splitlines()
            code.append("\n".join("pass" if line.startswith("!") else line for line in lines))
    source = "\n".join(code)
    compile(source, path, "exec")
    assert "run_hybrid_eval.py" in source and 'run_stage("generate")' in source and 'run_stage("evaluate")' in source
    assert "RESUME_FROM" in source and "semwm_eval_results.zip" in source
