"""Exercise the result directory contract, grouped statistics and summary exports."""

import csv
import json
import math

import pytest

from summarize_results import METRICS, main, summarize_results


def make_run(root, name, score=0.5, models=("lstm",), **settings):
    """Write a minimal, complete experiment using the training CLI's file formats."""
    directory = root / name
    directory.mkdir()
    run = {
        "dataset": "meld", "target": "utterance", "models": list(models),
        "class_weighting": True, "sizes": dict.fromkeys(("train", "dev", "test"), 1),
        **settings,
    }
    (directory / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (directory / "splits.csv").write_text("split,sample,group,label\ntrain,a,A,x\ndev,b,B,x\ntest,c,C,x\n",
                                          encoding="utf-8-sig")
    with (directory / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", *METRICS))
        writer.writerows((model, score, score / 2, score / 4, score * 10) for model in models)
    return directory


def test_group_statistics_and_exports(tmp_path, capsys):
    make_run(tmp_path, "old", score=0.2, models=("lstm", "cnn"))
    make_run(tmp_path, "repeat", score=0.6, pooling="last", grad_clip=0)
    make_run(tmp_path, "new", pooling="mean", grad_clip=1)
    rows, skipped = summarize_results(tmp_path)
    assert not skipped
    assert len(rows) == 3
    legacy = next(row for row in rows if row["pooling"] == "last")
    assert legacy["n"] == 2
    for metric, factor in zip(METRICS, (1, 0.5, 0.25, 10)):
        assert legacy[f"{metric}_mean"] == pytest.approx(0.4 * factor)
        assert legacy[f"{metric}_std"] == pytest.approx(math.sqrt(0.08) * factor)
    assert all(row["accuracy_std"] == 0 for row in rows if row["n"] == 1)

    csv_out, json_out = tmp_path / "summary.csv", tmp_path / "summary.json"
    assert main([str(tmp_path), "--csv", str(csv_out), "--json", str(json_out)]) == 0
    assert not capsys.readouterr().err
    assert json.loads(json_out.read_text(encoding="utf-8")) == rows
    with csv_out.open(encoding="utf-8-sig", newline="") as stream:
        exported = list(csv.DictReader(stream))
    assert len(exported) == len(rows)
    assert float(exported[0]["macro_f1_mean"]) == rows[0]["macro_f1_mean"]


@pytest.mark.parametrize("option,value", [
    ("class_weighting", False), ("pooling", "mean_max"), ("grad_clip", 1),
    ("context_window", 2), ("eeg_baseline", True), ("svm_tune", True),
    ("dataset", "dreamer"), ("target", "valence"),
])
def test_different_experiment_settings_stay_separate(tmp_path, option, value):
    make_run(tmp_path, "first")
    make_run(tmp_path, "second", **{option: value})
    rows, skipped = summarize_results(tmp_path)
    assert not skipped
    assert [row["n"] for row in rows] == [1, 1]


def test_incomplete_runs_skipped_as_a_whole(tmp_path):
    make_run(tmp_path, "complete")
    short = make_run(tmp_path, "short")
    run_file = short / "run.json"
    run = json.loads(run_file.read_text(encoding="utf-8"))
    run["models"].append("svm")
    run_file.write_text(json.dumps(run), encoding="utf-8")
    missing = make_run(tmp_path, "missing")
    (missing / "metrics.csv").unlink()
    bad_split = make_run(tmp_path, "truncated_split")
    with (bad_split / "splits.csv").open("a", encoding="utf-8") as stream:
        stream.write("test,extra,D,x\n")
    invalid = make_run(tmp_path, "nonfinite", score=float("nan"))
    rows, skipped = summarize_results(tmp_path)
    assert [row["n"] for row in rows] == [1]
    assert set(skipped) == {short, missing, bad_split, invalid}
    assert "expected metrics" in skipped[short]
    assert "metrics.csv" in skipped[missing]
