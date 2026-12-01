"""Test seed-normalized confusion rates and ID-matched MELD subset scores."""

import csv
import json
import shutil
from collections import Counter

import numpy as np
import pytest
from sklearn.metrics import classification_report, confusion_matrix

from analysis_errors import audit_predictions, benchmark_errors, meld_context_diagnostics
from data import MELD_FILES, MELD_LABELS


def write_table(path, headings, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headings)
        writer.writerows(rows)


def make_run(root, dataset, target, seed, classes, rows, *, sources=(), window=0):
    folder = root / dataset / target / f"seed-{seed}-example"
    folder.mkdir(parents=True)
    true = [row[1] for row in rows]
    predicted = [row[2] for row in rows]
    run = {
        "dataset": dataset, "target": target, "seed": seed, "classes": classes,
        "models": ["svm"], "sources": [str(path) for path in sources], "context_window": window,
        "class_counts": {"test": dict(Counter(true))}, "sizes": {"test": len(rows)},
    }
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    write_table(folder / "svm_predictions.csv", ("sample", "true", "predicted"), rows)
    write_table(folder / "splits.csv", ("split", "sample", "group", "label"),
                [("test", sample, sample.rsplit(":", 1)[0], label) for sample, label, _ in rows])
    matrix = confusion_matrix(true, predicted, labels=classes)
    write_table(folder / "svm_confusion.csv", ("true/predicted", *classes),
                [(label, *r) for label, r in zip(classes, matrix)])
    classification = classification_report(true, predicted, labels=classes, output_dict=True, zero_division=0)
    (folder / "svm_classification.json").write_text(json.dumps(classification), encoding="utf-8")
    return folder


@pytest.fixture
def meld_runs(tmp_path):
    source = tmp_path / "data"
    source.mkdir()
    utterances = [("Hey!", "neutral"), ("Hey!", "joy"), ("Come on!", "anger"),
                  ("Come on now!", "sadness")]
    for name, split in MELD_FILES.items():
        rows = utterances if split == "test" else [("Hi.", "neutral")]
        write_table(source / name, ("Dialogue_ID", "Utterance_ID", "Speaker", "Utterance", "Emotion"),
                    [(1, i, "Monica", text, emotion) for i, (text, emotion) in enumerate(rows)])
    baseline = tmp_path / "benchmark"
    context = tmp_path / "meld_context"
    for root, window, predictions in [
        (baseline, 0, ["neutral", "neutral", "joy", "sadness"]),
        (context, 2, ["neutral", "joy", "anger", "neutral"]),
    ]:
        rows = [(f"test:1:{i}", label, pred)
                for i, ((_, label), pred) in enumerate(zip(utterances, predictions))]
        make_run(root, "meld", "utterance", 42, MELD_LABELS, rows[::-1] if window else rows,
                 sources=[source], window=window)
    return baseline, context


def test_confusions_normalize_each_seed_and_preserve_counts(tmp_path):
    labels = ("low", "high")
    # Different test supports make the seed mean distinguishable from pooled row rates.
    for seed, outcomes in [
        (17, [("low", "low")] * 3 + [("high", "low"), ("high", "high")]),
        (42, [("low", "high")] * 2 + [("high", "high")] * 3),
    ]:
        make_run(tmp_path, "deap", "arousal", seed, labels,
                 [(f"s01:{i}", true, pred) for i, (true, pred) in enumerate(outcomes)])

    task = benchmark_errors(tmp_path)["deap/arousal"]
    model = task["models"]["svm"]
    np.testing.assert_allclose(model["row_normalized_mean"], [[0.5, 0.5], [0.25, 0.75]])
    assert model["seed_42"]["counts"] == [[0, 2], [0, 3]]
    assert model["seed_42"]["row_normalized"] == [[0, 1], [0, 1]]
    low = model["per_class"]["low"]
    assert low["recall"]["mean"] == pytest.approx(0.5)
    assert low["recall"]["std"] == pytest.approx(2 ** -0.5)
    assert low["precision"]["mean"] == pytest.approx(3 / 8)
    assert low["f1"]["mean"] == pytest.approx(3 / 7)
    for pairs in (model["top_confusions"], task["top_confusions"]):
        assert len(pairs) == 2
        pair = pairs[0]
        assert (pair["true"], pair["predicted"], pair["count"]) == ("low", "high", 2)
        assert pair["percent_of_true"] == pytest.approx(40)
        assert pair["percent_of_errors"] == pytest.approx(200 / 3)


def test_context_joins_samples_and_uses_original_turn_length(meld_runs):
    result = meld_context_diagnostics(*meld_runs)
    assert "input_controls" not in result
    hey = result["hey"]
    assert hey["count"] == 2
    assert {key: n for key, n in hey["true_label_counts"].items() if n} == {"joy": 1, "neutral": 1}
    scores = hey["models"]["svm"]
    by_seed = scores["per_seed"]["42"]
    assert by_seed["context_0"]["accuracy"] == pytest.approx(1 / 2)
    assert by_seed["context_2"]["accuracy"] == 1
    assert by_seed["context_2"]["predictions_by_sample"] == {"test:1:0": "neutral", "test:1:1": "joy"}
    assert scores["paired_delta"]["accuracy"]["mean"] == pytest.approx(1 / 2)
    short = result["short_utterances"]
    assert short["count"] == 3
    scores = short["models"]["svm"]
    assert scores["per_seed"]["42"]["context_2"]["macro_f1"] == pytest.approx(3 / 7)
    assert scores["paired_delta"]["accuracy"]["mean"] == pytest.approx(2 / 3)


@pytest.fixture
def controlled_meld_runs(meld_runs):
    for root in meld_runs:
        path = next(root.rglob("run.json"))
        run = json.loads(path.read_text(encoding="utf-8"))
        run.update(models=["svm", "cnn"], model_params={"svm": None, "cnn": 503},
                   max_seq_len=80)
        if run["context_window"] == 2:
            run.update(context_text_only=True, text_max_len=80)
        path.write_text(json.dumps(run), encoding="utf-8")
        shutil.copyfile(path.with_name("svm_predictions.csv"), path.with_name("cnn_predictions.csv"))
    return meld_runs


def test_controlled_context_keeps_initial_turn_and_model_capacity(controlled_meld_runs):
    controls = meld_context_diagnostics(*controlled_meld_runs)["input_controls"]
    assert controls["dialogue_initial_test_count"] == 1
    assert controls["dialogue_initial_hey_count"] == 1
    assert controls["all_initial_inputs_identical"] is True
    assert controls["neural_parameter_counts_by_seed"]["42"]["cnn"] == 503


@pytest.mark.parametrize("field,value", [
    ("max_seq_len", 160), ("model_params", {"svm": None, "cnn": 601}),
])
def test_controlled_context_rejects_changed_actual_cap_or_capacity(controlled_meld_runs, field, value):
    _, context = controlled_meld_runs
    path = next(context.rglob("run.json"))
    run = json.loads(path.read_text(encoding="utf-8"))
    run[field] = value
    path.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError):
        meld_context_diagnostics(*controlled_meld_runs)


@pytest.mark.parametrize("column,value", [("true", "anger"), ("sample", "test:99:99")])
def test_context_refuses_mismatched_truth_or_sample(meld_runs, column, value):
    _, context = meld_runs
    path = next(context.rglob("svm_predictions.csv"))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[-1][column] = value
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, ("sample", "true", "predicted"))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        meld_context_diagnostics(*meld_runs)


@pytest.mark.parametrize("changed", ["predictions", "split_id", "accuracy", "macro_f1",
                                     "weighted_f1", "classification", "confusion"])
def test_audit_predictions_checks_run_artifacts(tmp_path, changed):
    labels = ("low", "high")
    outcomes = [("low", "low")] * 3 + [("low", "high")] + [("high", "high")] * 2
    rows = [(f"s07:{i:02}", actual, pred) for i, (actual, pred) in enumerate(outcomes, 1)]
    folder = make_run(tmp_path, "dreamer", "valence", 17, labels, rows)
    manifest = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    metrics = {"svm": {"accuracy": 5 / 6, "macro_f1": 29 / 35, "weighted_f1": 88 / 105}}
    audit_predictions(folder, manifest, metrics)

    if changed == "predictions":
        rows[0] = ("s07:01", "low", "high")
        write_table(folder / "svm_predictions.csv", ("sample", "true", "predicted"), rows)
    elif changed == "split_id":
        split_rows = [("test", key, "s07", actual) for key, actual, _ in rows]
        split_rows[0] = ("test", "s07:99", "s07", "low")
        write_table(folder / "splits.csv", ("split", "sample", "group", "label"), split_rows)
    elif changed == "classification":
        path = folder / "svm_classification.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        report["high"]["recall"] = 0.75
        path.write_text(json.dumps(report), encoding="utf-8")
    elif changed == "confusion":
        write_table(folder / "svm_confusion.csv", ("true/predicted", *labels),
                    [("low", 2, 2), ("high", 0, 2)])
    else:
        metrics["svm"][changed] = 0.5
    with pytest.raises(ValueError):
        audit_predictions(folder, manifest, metrics)
