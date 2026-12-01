"""Aggregate held-out confusions and evaluate matched MELD dialogue turns."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from data import load_dataset
from models import tokenize


def _seed_stats(values):
    values = list(map(float, values))
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def _runs(root, task="*/*"):
    for path in sorted(Path(root).glob(f"{task}/seed-*/run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if (run["dataset"], run["target"]) != (path.parents[2].name, path.parents[1].name):
            raise ValueError(f"Run task disagrees with directory: {path}")
        yield path.parent, run


def _confusion_counts(path, labels):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        rows = list(reader)
    if header != ["true/predicted", *labels] or [row[0] for row in rows] != labels:
        raise ValueError(f"Inconsistent confusion labels in {path}")
    matrix = np.array([row[1:] for row in rows], dtype=np.int64)
    if matrix.shape != (len(labels), len(labels)) or (matrix < 0).any():
        raise ValueError(f"Invalid confusion counts in {path}")
    return matrix


def _ratio(numerator, denominator):
    """Match the benchmark's zero_division=0 policy."""
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def _top_confusions(counts, labels):
    errors = int(counts.sum() - counts.trace())
    row_totals = counts.sum(axis=1)
    pairs = [(i, j) for i, j in np.ndindex(counts.shape) if i != j and counts[i, j] > 0]
    pairs.sort(key=lambda pair: -int(counts[pair]))
    return [
        {"true": labels[i], "predicted": labels[j], "count": int(counts[i, j]),
         "percent_of_true": float(100 * counts[i, j] / row_totals[i]),
         "percent_of_errors": float(100 * counts[i, j] / errors)}
        for i, j in pairs[:5]
    ]


def _class_scores(counts):
    support = counts.sum(axis=-1)
    predicted = counts.sum(axis=-2)
    correct = counts.diagonal(axis1=-2, axis2=-1)
    return {
        "precision": _ratio(correct, predicted),
        "recall": _ratio(correct, support),
        "f1": _ratio(2 * correct, predicted + support),
    }


def _model_errors(by_seed, labels):
    if 42 not in by_seed:
        raise ValueError("Missing seed 42 confusion matrix")
    seeds = sorted(by_seed)
    counts = np.stack([by_seed[seed] for seed in seeds])
    support = counts.sum(axis=2)
    scores = _class_scores(counts)
    normalized = _ratio(counts, support[:, :, None])
    return {
        "seeds": seeds,
        "per_class": {label: {name: _seed_stats(values[:, idx]) for name, values in scores.items()}
                      for idx, label in enumerate(labels)},
        "row_normalized_mean": normalized.mean(axis=0).tolist(),
        "seed_42": {"counts": by_seed[42].tolist(),
                    "row_normalized": normalized[seeds.index(42)].tolist()},
        "top_confusions": _top_confusions(counts.sum(axis=0), labels),
    }


def benchmark_errors(benchmark_root: Path) -> dict:
    """Compute per-seed metrics first, then aggregate with equal weight per seed."""
    tasks = defaultdict(lambda: defaultdict(dict))
    class_orders = {}
    for directory, run in _runs(benchmark_root):
        task = f"{run['dataset']}/{run['target']}"
        labels = class_orders.setdefault(task, run["classes"])
        if labels != run["classes"]:
            raise ValueError(f"Class order differs at {directory}")
        for model in run["models"]:
            by_seed = tasks[task][model]
            if run["seed"] in by_seed:
                raise ValueError(f"Duplicate {task}/{model} seed {run['seed']}")
            by_seed[run["seed"]] = _confusion_counts(directory / f"{model}_confusion.csv", labels)
    result = {}
    for task, models in tasks.items():
        labels = class_orders[task]
        pooled = np.sum([m for by_seed in models.values() for m in by_seed.values()], axis=0)
        result[task] = {
            "labels": labels,
            "matrix_axes": ["true", "predicted"],
            "models": {model: _model_errors(by_seed, labels) for model, by_seed in models.items()},
            "top_confusions": _top_confusions(pooled, labels),
            "top_confusions_basis": "Directed errors ranked by count, pooling predictions across "
                                    "seeds for each model and across seeds and models at task level. "
                                    "Repeated test examples count once per prediction.",
        }
    return result


def _meld_predictions(root, window):
    paths, sources, labels = {}, None, None
    for directory, run in _runs(root, "meld/utterance"):
        if run["context_window"] != window:
            raise ValueError(f"Expected MELD context_window={window} at {directory}")
        if sources is None:
            sources, labels = run["sources"], run["classes"]
        if (sources, labels) != (run["sources"], run["classes"]):
            raise ValueError(f"MELD sources or class order differ at {directory}")
        for model in run["models"]:
            key = (model, run["seed"])
            if key in paths:
                raise ValueError(f"Duplicate MELD prediction file for {key}: {directory}")
            paths[key] = directory / f"{model}_predictions.csv"
    if not paths:
        raise ValueError(f"No MELD context_window={window} runs under {root}")
    return paths, sources, labels


def _matched_predictions(path, truth, labels):
    """Verify the full test ID set and each true/predicted label."""
    predictions = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["sample"]
            if key in predictions or truth.get(key) != row["true"] or row["predicted"] not in labels:
                raise ValueError(f"Duplicate sample, unexpected sample or label mismatch for {key} in {path}")
            predictions[key] = row["predicted"]
    if predictions.keys() != truth.keys():
        raise ValueError(f"Prediction sample IDs differ from official test IDs in {path}")
    return predictions


def _check_scores(actual, expected, location):
    for metric, value in expected.items():
        recorded = actual.get(metric)
        if recorded is None or not math.isclose(float(recorded), value, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{location}: {metric} differs (saved {recorded}, recomputed {value})")


def audit_predictions(directory: Path, manifest: dict, metrics: dict) -> None:
    """Recompute reported test metrics and confusions from predictions joined by ID."""
    classes = list(manifest["classes"])
    truth = {}
    with (directory / "splits.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "test":
                key, label = row["sample"], row["label"]
                if not key or key in truth or label not in classes:
                    raise ValueError(f"{directory}: duplicate/invalid test sample {key} or label {label}")
                truth[key] = label
    if (not truth or len(truth) != manifest["sizes"]["test"]
            or Counter(truth.values()) != Counter(manifest["class_counts"]["test"])):
        raise ValueError(f"{directory}: manifest and test split counts differ")
    if set(metrics) != set(manifest["models"]):
        raise ValueError(f"{directory}: metrics and manifest models differ")
    for model in manifest["models"]:
        predicted = _matched_predictions(directory / f"{model}_predictions.csv", truth, classes)
        counts = confusion_matrix(list(truth.values()), [predicted[key] for key in truth], labels=classes)
        path = directory / f"{model}_confusion.csv"
        if not np.array_equal(counts, _confusion_counts(path, classes)):
            raise ValueError(f"{path}: saved confusion differs from predictions")
        scores = _class_scores(counts)
        support = counts.sum(axis=1)
        overall = {
            "accuracy": counts.trace() / counts.sum(),
            "macro_f1": scores["f1"].mean(),
            "weighted_f1": np.average(scores["f1"], weights=support),
        }
        _check_scores(metrics[model], overall, f"{directory}/metrics.csv ({model})")
        path = directory / f"{model}_classification.json"
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        for i, label in enumerate(classes):
            expected = {"precision": scores["precision"][i], "recall": scores["recall"][i],
                        "f1-score": scores["f1"][i], "support": support[i]}
            _check_scores(report.get(label, {}), expected, f"{path} ({label})")


def _subset_scores(keys, truth, predictions, classes, include_examples):
    actual = [truth[key] for key in keys]
    predicted = [predictions[key] for key in keys]
    result = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=classes, average="macro", zero_division=0)),
        "correct_count": sum(t == p for t, p in zip(actual, predicted)),
        "prediction_counts": dict(Counter(predicted)),
    }
    if include_examples:
        result["predictions_by_sample"] = dict(zip(keys, predicted))
    return result


def meld_context_diagnostics(benchmark_root: Path, context_root: Path, dataset_root: Path | None = None) -> dict:
    """Compare windows on identical original turns, with the benchmark's full class list."""
    baseline, sources, labels = _meld_predictions(benchmark_root, 0)
    context, other_sources, other_labels = _meld_predictions(context_root, 2)
    if baseline.keys() != context.keys() or (other_sources, other_labels) != (sources, labels):
        raise ValueError("MELD models, seeds, sources or classes differ between context settings")
    local_sources = ([Path(dataset_root) / PureWindowsPath(path).name for path in sources]
                     if dataset_root is not None else [Path(path) for path in sources])
    samples, classes = load_dataset("meld", local_sources, None, context_window=0)
    if list(classes) != labels:
        raise ValueError("MELD source and prediction class lists differ")
    test = [s for s in samples if s.split == "test"]
    truth = {s.key: s.label for s in test}
    keys = {
        "hey": [s.key for s in test if s.value.strip() == "Hey!"],
        "short_utterances": [s.key for s in test if len(tokenize(s.value)) <= 3],
    }
    definitions = {
        "hey": "Case-sensitive exact match to Hey! after trimming surrounding whitespace.",
        "short_utterances": "At most 3 models.tokenize tokens in the current utterance alone. "
                            "Punctuation counts as tokens and contractions stay together.",
    }
    result = {
        subset: {"definition": definitions[subset], "count": len(ids),
                 "true_label_counts": dict(Counter(truth[key] for key in ids)),
                 "models": {}}
        for subset, ids in keys.items()
    }
    result["hey"]["true_labels_by_sample"] = {key: truth[key] for key in keys["hey"]}
    result["scoring"] = "Macro-F1 uses all benchmark classes, zero_division=0. Each seed is equally weighted."
    metrics = ("accuracy", "macro_f1")
    for model, seed in sorted(baseline):
        p0 = _matched_predictions(baseline[model, seed], truth, classes)
        p2 = _matched_predictions(context[model, seed], truth, classes)
        for subset, ids in keys.items():
            if not ids:
                raise ValueError(f"No MELD samples match {subset}")
            base = _subset_scores(ids, truth, p0, classes, subset == "hey")
            changed = _subset_scores(ids, truth, p2, classes, subset == "hey")
            record = result[subset]["models"].setdefault(model, {"per_seed": {}})
            record["per_seed"][str(seed)] = {
                "context_0": base, "context_2": changed,
                "paired_delta": {m: changed[m] - base[m] for m in metrics},
            }
    for subset in keys:
        for record in result[subset]["models"].values():
            for setting in ("context_0", "context_2", "paired_delta"):
                record[setting] = {m: _seed_stats(seed[setting][m] for seed in record["per_seed"].values())
                                   for m in metrics}
    return result
