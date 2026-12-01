"""Dataset splits, length percentiles and repeated group holdouts in the report."""

import csv
import json

import pytest

import analysis_datasets as analysis


def write_table(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


@pytest.fixture
def benchmark(tmp_path, monkeypatch):
    root = tmp_path / "benchmark"
    lengths = {"a": 1, "b": 3, "c": 10, "d": 11}
    length_calls = []

    def measure(dataset, sources):
        length_calls.append((dataset, sources))
        return lengths

    monkeypatch.setattr(analysis, "measure_lengths", measure)
    rows = [
        ("train", "a", "s01", "low"),
        ("dev", "b", "s02", "high"),
        ("test", "c", "s03", "high"),
        ("test", "d", "s04", "low"),
    ]
    for seed in (17, 42):
        directory = root / "deap" / "valence" / f"seed-{seed}"
        directory.mkdir(parents=True)
        record = {
            "dataset": "deap", "target": "valence", "classes": ["low", "high"],
            "models": ["svm"], "seed": seed,
            "sizes": {"train": 1, "dev": 1, "test": 2},
            "sources": [r"D:\local\dataset\archive(1).zip"],
            "class_counts": {"train": {"low": 1}, "dev": {"high": 1}, "test": {"low": 1, "high": 1}},
        }
        (directory / "run.json").write_text(json.dumps(record), encoding="utf-8")
        write_table(directory / "splits.csv", ["split", "sample", "group", "label"], rows)
        # Prediction order deliberately differs from the split table.
        pred = [("d", "low", "low"), ("c", "high", "high" if seed == 42 else "low")]
        write_table(directory / "svm_predictions.csv", ["sample", "true", "predicted"], pred)
        metrics = ("svm", 1, 1) if seed == 42 else ("svm", .5, 1 / 3)
        write_table(directory / "metrics.csv", ["model", "accuracy", "macro_f1"], [metrics])
    return root, tmp_path / "dataset", length_calls


def test_overview_and_group_scores(benchmark):
    root, source, calls = benchmark
    overview, groups = analysis.analyze_datasets(root, source)
    result = overview["deap/valence"]
    assert calls == [("deap", [source / "archive(1).zip"])]
    assert result["all"]["class_counts"] == {"low": 2, "high": 2}
    assert result["all"]["group_count"] == 4
    assert result["all"]["sequence_length"] == pytest.approx(
        {"mean": 6.25, "median": 6.5, "p95": 10.85, "max": 11})
    assert result["by_seed"]["17"]["train"]["majority_to_minority_ratio"] is None
    assert result["by_seed"]["42"]["test"]["majority_to_minority_ratio"] == 1
    cross = groups["deap/valence"]
    assert cross["by_seed"]["17"]["test_group_ids"] == ["s03", "s04"]
    group = cross["by_seed"]["42"]["groups"]["s03"]
    assert group["models"]["svm"] == {"accuracy": 1, "macro_f1": .5}
    assert cross["balance_vs_macro_f1"]["svm"] == {
        "n_seeds": 2, "test_macro_f1_sample_variance": pytest.approx(2 / 9),
        "pearson_r": None, "undefined_reason": "constant test majority fraction across seeds",
    }
    json.dumps([overview, groups], allow_nan=False)


def test_balance_association_is_measured_across_seeds():
    values = [(.5, .7), (.6, .6), (.7, .5)]
    seeds = {i: {"test": {"majority_fraction": x, "models": {"cnn": {"macro_f1": y}}}}
             for i, (x, y) in enumerate(values)}
    assert analysis._balance_association(seeds, "cnn")["pearson_r"] == pytest.approx(-1)


@pytest.mark.parametrize(("file", "old", "new", "error"), [
    ("svm_predictions.csv", "c,high,low", "d,high,low", "Invalid prediction"),
    ("splits.csv", "test,c,s03", "test,c,s01", "crosses splits"),
    ("metrics.csv", "svm,0.5", "svm,0.4", "disagree"),
    ("splits.csv", "test,c,s03", "test,new,s03", "different sample IDs"),
])
def test_inconsistent_benchmark_fails_loudly(benchmark, file, old, new, error):
    root, source, _ = benchmark
    path = root / "deap/valence/seed-17" / file
    content = path.read_text(encoding="utf-8")
    assert old in content
    path.write_text(content.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        analysis.analyze_datasets(root, source)
