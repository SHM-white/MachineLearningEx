"""Exercise the report's source reconciliation, seed summaries and public verification CLI."""

import csv
import json
from copy import deepcopy

import pytest

import analyze_results as analysis
from summarize_results import _group, summarize_results, write_summary


def source_run(root, seed, score):
    folder = root / "meld" / "utterance" / f"seed-{seed}-example"
    folder.mkdir(parents=True)
    models = ["svm", "cnn", "lstm", "transformer"]
    info = {"dataset": "meld", "target": "utterance", "models": models, "class_weighting": True,
            "pooling": "mean", "grad_clip": 1., "seed": seed, "eeg_baseline": False,
            "context_window": 0, "svm_tune": False, "sizes": {"train": 1, "dev": 1, "test": 1},
            "model_params": {"svm": None, "cnn": 10, "lstm": 20, "transformer": 30}}
    (folder / "run.json").write_text(json.dumps(info), encoding="utf-8")
    (folder / "splits.csv").write_text("split,sample,group,label\ntrain,a,x,joy\ndev,b,y,joy\ntest,c,z,joy\n")
    with (folder / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", *analysis.METRICS, "best_epoch", "best_dev_macro_f1"])
        for i, model in enumerate(models):
            writer.writerow([model, score, score + i / 100, score, 1, 3 if i else None, .6 if i else None])
    return folder


def test_benchmark_report_checks_every_saved_summary_column(tmp_path):
    for seed, value in [(17, .4), (42, .6)]:
        source_run(tmp_path, seed, value)
    runs = analysis.read_scope(tmp_path)["meld/utterance"]
    task = analysis.benchmark_summary({"meld/utterance": runs})["meld/utterance"]
    assert task["best_models_by_macro_f1"] == ["transformer"]
    svm = task["models"]["svm"]
    assert svm["macro_f1"] == {"mean": .5, "std": pytest.approx(2 ** .5 / 10),
                               "n": 2, "min": .4, "max": .6, "per_seed": {17: .4, 42: .6}}
    assert svm["best_epoch"]["mean"] is None
    assert svm["model_params"]["n"] == 0
    groups = {_group(runs[42].manifest, model): metrics for model, metrics in task["models"].items()}
    rows, _ = summarize_results(tmp_path)
    write_summary(rows, tmp_path / "summary.csv", tmp_path / "summary.json")
    assert analysis.check_summary(tmp_path, groups) == {
        "groups": 4, "model_observations": 8, "skipped_incomplete_runs": 0}
    broken = deepcopy(groups)
    next(iter(broken.values()))["accuracy"]["mean"] = .9
    with pytest.raises(ValueError, match="report and summary disagree"):
        analysis.check_summary(tmp_path, broken)
    original_csv = (tmp_path / "summary.csv").read_text(encoding="utf-8-sig")
    (tmp_path / "summary.csv").write_text(original_csv.replace("0.5,", "0.8,", 1), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="summary.csv"):
        analysis.check_summary(tmp_path, groups)


def test_duplicate_seed_is_not_silently_averaged(tmp_path):
    import shutil
    folder = source_run(tmp_path, 42, .4)
    shutil.copytree(folder, folder.with_name("seed-42-another"))
    with pytest.raises(ValueError, match="duplicate seed"):
        analysis.read_scope(tmp_path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_strict_json(tmp_path, token):
    path = tmp_path / "bad.json"
    path.write_text(f'{{"value":{token}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON number"):
        analysis.read_json(path)


def test_check_cli_reads_both_published_artifacts_without_overwriting(tmp_path, monkeypatch):
    payload = {"verification": {"n": 1}, "legend": "情绪", "seeds": {42: 1}}
    monkeypatch.setattr(analysis, "build_report",
                        lambda *_: (payload, ["实验分组"], [{"实验分组": "benchmark"}]))
    args = ["--results-root", str(tmp_path)]
    assert analysis.main(args) == 0
    assert analysis.main([*args, "--check"]) == 0
    ledger = tmp_path / "课设实验汇总.csv"
    assert ledger.read_bytes().startswith(b"\xef\xbb\xbf")
    ledger.write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="saved ledger"):
        analysis.main([*args, "--check"])
    assert ledger.read_text(encoding="utf-8") == "modified"
    assert analysis.main(args) == 0
    output = tmp_path / "report_data.json"
    output.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="saved report"):
        analysis.main([*args, "--check"])
