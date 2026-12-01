"""Describe benchmark samples, their saved splits, and held-out group performance."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath
from statistics import variance

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from analysis_lengths import measure_lengths
from data import GROUPED_SPLITS


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _balance(rows, classes):
    counts = Counter(row["label"] for row in rows)
    if not counts or counts.keys() - set(classes):
        raise ValueError("Empty group or unrecognized class in splits.csv")
    ordered = {label: counts[label] for label in classes}
    minimum, maximum = min(ordered.values()), max(ordered.values())
    return {
        "sample_count": len(rows),
        "class_counts": ordered,
        "majority_fraction": maximum / len(rows),
        "majority_to_minority_ratio": maximum / minimum if minimum else None,
    }


def _describe(rows, classes, lengths):
    values = [lengths[row["sample"]] for row in rows]
    return {
        **_balance(rows, classes),
        "group_count": len({row["group"] for row in rows}),
        "sequence_length": {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95, method="linear")),
            "max": max(values),
        },
    }


def _partitions(rows, classes, lengths, run):
    """Audit identity, disjointness and saved manifest totals before reporting them."""
    partitions = {split: [] for split in GROUPED_SPLITS}
    keys = set()
    group_split = {}
    for row in rows:
        key, group, split = row["sample"], row["group"], row["split"]
        if key in keys or not group or split not in partitions:
            raise ValueError(f"Duplicate sample, missing group, or invalid split for {key}")
        if group_split.setdefault(group, split) != split:
            raise ValueError(f"Group {group} crosses splits")
        keys.add(key)
        partitions[split].append(row)
    if keys != lengths.keys():
        raise ValueError("Source samples and benchmark splits have different sample IDs")
    for split, subset in partitions.items():
        counts = Counter(r["label"] for r in subset)
        if (len(subset) != run["sizes"][split] or counts != Counter(run["class_counts"][split])
                or counts.keys() - set(classes)):
            raise ValueError(f"{split} labels or sizes differ from run.json")
    return partitions


def _scores(rows, predictions, classes):
    truth = [row["label"] for row in rows]
    pred = [predictions[row["sample"]] for row in rows]
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, labels=classes, average="macro", zero_division=0)),
    }


def _group_scores(directory, models, classes, test_rows):
    members = defaultdict(list)
    truth = {}
    for row in test_rows:
        members[row["group"]].append(row)
        truth[row["sample"]] = row["label"]
    groups = {group: {**_balance(rows, classes), "models": {}} for group, rows in sorted(members.items())}
    test = {**_balance(test_rows, classes), "models": {}}
    metrics = {r["model"]: r for r in _rows(directory / "metrics.csv")}
    for model in models:
        predictions = {}
        for row in _rows(directory / f"{model}_predictions.csv"):
            key = row["sample"]
            if (key in predictions or truth.get(key) != row["true"] or row["predicted"] not in classes):
                raise ValueError(f"Invalid prediction for {key} in {directory.name}/{model}")
            predictions[key] = row["predicted"]
        if predictions.keys() != truth.keys():
            raise ValueError(f"Incomplete predictions for {directory.name}/{model}")
        scores = _scores(test_rows, predictions, classes)
        if any(not math.isclose(value, float(metrics[model][name]), abs_tol=1e-12, rel_tol=0)
               for name, value in scores.items()):
            raise ValueError(f"Test predictions disagree with metrics.csv for {directory.name}/{model}")
        test["models"][model] = scores
        for group, rows in members.items():
            groups[group]["models"][model] = _scores(rows, predictions, classes)
    return {"test_group_ids": sorted(groups), "test": test, "groups": groups}


def _balance_association(by_seed, model):
    """Use one observation per split to avoid counting individual trials as independent."""
    fractions = [row["test"]["majority_fraction"] for row in by_seed.values()]
    scores = [row["test"]["models"][model]["macro_f1"] for row in by_seed.values()]
    if len(scores) < 2:
        reason = "fewer than two seeds"
    elif max(fractions) == min(fractions):
        reason = "constant test majority fraction across seeds"
    elif max(scores) == min(scores):
        reason = "constant test Macro-F1 across seeds"
    else:
        reason = None
    return {
        "n_seeds": len(scores),
        "test_macro_f1_sample_variance": variance(scores) if len(scores) > 1 else None,
        "pearson_r": None if reason else float(np.corrcoef(fractions, scores)[0, 1]),
        "undefined_reason": reason,
    }


LENGTH_UNITS = {
    "meld": "utterance tokens from models.tokenize, before neural truncation or padding",
    "ravdess": "pooled log-mel frames after the five-second input cap",
    "ravdess-song": "pooled log-mel frames after the five-second input cap",
    "deap": "complete two-second stimulus EEG windows, excluding pre-trial baseline",
    "dreamer": "complete two-second stimulus EEG windows, excluding pre-trial baseline",
}


def analyze_datasets(benchmark_root: Path, dataset_root: Path) -> tuple[dict, dict]:
    """Return dataset overviews and group analyses indexed by dataset/target."""
    overview, group_analysis = {}, {}
    length_cache, sample_identities = {}, {}
    for manifest in sorted(Path(benchmark_root).glob("*/*/seed-*/run.json")):
        run = json.loads(manifest.read_text(encoding="utf-8-sig"))
        directory = manifest.parent
        dataset = run["dataset"]
        task, seed = f"{dataset}/{run['target']}", str(run["seed"])
        classes = run["classes"]
        # Source paths in the manifests may use a different machine's absolute prefix.
        sources = tuple(Path(dataset_root) / PureWindowsPath(source).name for source in run["sources"])
        cache_key = (dataset, sources)
        if cache_key not in length_cache:
            length_cache[cache_key] = measure_lengths(dataset, list(sources))
        lengths = length_cache[cache_key]
        rows = _rows(directory / "splits.csv")
        partitions = _partitions(rows, classes, lengths, run)
        identity = {row["sample"]: (row["group"], row["label"]) for row in rows}
        if task not in overview:
            sample_identities[task] = identity
            overview[task] = {
                "classes": classes,
                "group_unit": "dialogue" if dataset == "meld" else
                              "actor" if dataset.startswith("ravdess") else "subject",
                "sequence_length_unit": LENGTH_UNITS[dataset],
                "percentile_method": "linear",
                "all": _describe(rows, classes, lengths),
                "by_seed": {},
            }
        info = overview[task]
        if sample_identities[task] != identity or info["classes"] != classes:
            raise ValueError(f"Sample identities, groups or labels changed between seeds for {task}")
        if seed in info["by_seed"]:
            raise ValueError(f"Duplicate benchmark observation for {task} seed {seed}")
        info["by_seed"][seed] = {split: _describe(subset, classes, lengths)
                                 for split, subset in partitions.items()}
        if dataset != "meld":
            section = group_analysis.setdefault(task, {
                "by_seed": {},
                "group_macro_f1_definition": "Unweighted mean over all task classes, undefined class F1 scored as zero.",
                "association_definition": "Pearson correlation of test majority-class fraction and test Macro-F1 across seeds. Descriptive only: held-out groups can recur across seeds.",
            })
            section["by_seed"][seed] = _group_scores(directory, run["models"], classes, partitions["test"])
    if not overview:
        raise ValueError(f"No benchmark runs under {benchmark_root}")
    for section in group_analysis.values():
        by_seed = section["by_seed"]
        models = next(iter(by_seed.values()))["test"]["models"]
        section["balance_vs_macro_f1"] = {model: _balance_association(by_seed, model) for model in models}
    return overview, group_analysis
