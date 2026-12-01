"""Seed-paired ablations and neural learning curves for the Round 3 report."""

import csv
import json
import math
from collections import Counter, defaultdict
from statistics import mean, stdev


SCORES = ("macro_f1", "accuracy", "weighted_f1")
TIE_TOLERANCE = 1e-12


def _stats(values):
    values = list(values)
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Expected at least one finite observation")
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def paired_metric(baseline, ablated):
    """Compare scores on identical seeds. SD is the sample SD across seed pairs."""
    if not baseline or set(baseline) != set(ablated):
        raise ValueError(f"Cannot pair different or empty seed sets: {sorted(baseline)}, {sorted(ablated)}")
    pairs = {
        str(seed): {"baseline": baseline[seed], "ablated": ablated[seed], "delta": ablated[seed] - baseline[seed]}
        for seed in sorted(baseline)
    }
    deltas = [p["delta"] for p in pairs.values()]
    wins = sum(d > TIE_TOLERANCE for d in deltas)
    losses = sum(d < -TIE_TOLERANCE for d in deltas)
    return {
        "n": len(pairs), "baseline": _stats(baseline.values()), "ablated": _stats(ablated.values()),
        "paired_delta": _stats(deltas), "wins": wins, "losses": losses, "ties": len(pairs) - wins - losses,
        "by_seed": pairs,
    }


def _scores(seed_runs, model, metric):
    return {seed: r[2][model][metric] for seed, r in seed_runs.items()}


def _compare_runs(index, baseline, ablated):
    """Pair every ablated task/model with its control. A control may include more models."""
    tasks = {}
    for task, runs in index[ablated].items():
        control = index[baseline][task]
        models = next(iter(runs.values()))[2]
        tasks[task] = {
            model: {metric: paired_metric(_scores(control, model, metric), _scores(runs, model, metric))
                    for metric in SCORES}
            for model in models
        }
    return {"baseline": baseline, "ablated": ablated, "tasks": tasks}


def _class_recalls(seed_runs, model):
    by_class = defaultdict(dict)
    for seed, (folder, manifest, _) in seed_runs.items():
        report = json.loads((folder / f"{model}_classification.json").read_text(encoding="utf-8-sig"))
        for label in manifest["classes"]:
            by_class[label][seed] = report[label]["recall"]
    return by_class


def _rank_models(scores):
    # Competition ranking gives equal scores a shared rank (1, 1, 3, ...).
    return {
        model: {"macro_f1": score, "rank": 1 + sum(s - score > TIE_TOLERANCE for s in scores.values())}
        for model, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    }


def _rank_change(fixed_scores, tuned_svm):
    fixed = _rank_models(fixed_scores)
    tuned = _rank_models(dict(fixed_scores, svm=tuned_svm))
    return {"fixed_c": fixed, "tuned_c": tuned, "svm_rank_changed": fixed["svm"]["rank"] != tuned["svm"]["rank"]}


def svm_rankings(benchmark_seedruns, tuned_seedruns):
    """Rank fixed and tuned SVM against exactly the same neural test observations."""
    if not benchmark_seedruns or set(benchmark_seedruns) != set(tuned_seedruns):
        raise ValueError("SVM rankings require identical nonempty seed sets")
    by_seed = {}
    for seed in sorted(benchmark_seedruns):
        fixed = {model: metrics["macro_f1"] for model, metrics in benchmark_seedruns[seed][2].items()}
        by_seed[str(seed)] = _rank_change(fixed, tuned_seedruns[seed][2]["svm"]["macro_f1"])
    models = next(iter(benchmark_seedruns.values()))[2]
    fixed_means = {model: mean(_scores(benchmark_seedruns, model, "macro_f1").values()) for model in models}
    tuned_mean = mean(_scores(tuned_seedruns, "svm", "macro_f1").values())
    return {"across_seeds": _rank_change(fixed_means, tuned_mean), "per_seed": by_seed}


def _predicted_class_usage(runs):
    """Summarize prediction concentration for individual BiLSTM fits."""
    usage = {}
    for seed, (folder, manifest, _) in sorted(runs.items()):
        with (folder / "lstm_predictions.csv").open(newline="", encoding="utf-8-sig") as stream:
            predictions = Counter(row["predicted"] for row in csv.DictReader(stream))
        label, count = predictions.most_common(1)[0]
        usage[str(seed)] = {"distinct_predicted_classes": len(predictions), "total_classes": len(manifest["classes"]),
                            "most_predicted_class": label, "most_predicted_share": count / sum(predictions.values())}
    return usage


def _pooling_analysis(index):
    names = {v: f"bilstm_pooling/{v}" for v in ("last_noclip", "last_clip", "mean_noclip", "mean_max")}
    contrasts = {name: _compare_runs(index, "benchmark", path) for name, path in names.items()}
    # Use the same five seeds for each corner of pooling (mean/last) x clipping (0/1).
    last_no, last_yes, mean_no = (names[v] for v in ("last_noclip", "last_clip", "mean_noclip"))
    factorial = {}
    for task in index[last_no]:
        cells = {
            "last_noclip": index[last_no][task], "last_clip": index[last_yes][task],
            "mean_noclip": index[mean_no][task], "mean_clip": index["benchmark"][task],
        }
        effects = {}
        for metric in SCORES:
            cell_scores = {cell: _scores(runs, "lstm", metric) for cell, runs in cells.items()}
            comparisons = {
                name: paired_metric(cell_scores[control], cell_scores[treated])
                for name, control, treated in (
                    ("clipping_at_last", "last_noclip", "last_clip"),
                    ("clipping_at_mean", "mean_noclip", "mean_clip"),
                    ("mean_vs_last_without_clipping", "last_noclip", "mean_noclip"),
                    ("mean_vs_last_with_clipping", "last_clip", "mean_clip"),
                )
            }
            clip_effects = [
                {int(seed): r["delta"] for seed, r in comparisons[name]["by_seed"].items()}
                for name in ("clipping_at_last", "clipping_at_mean")
            ]
            comparisons["clipping_by_pooling_interaction"] = paired_metric(*clip_effects)
            effects[metric] = comparisons
        usage = {cell: _predicted_class_usage(runs) for cell, runs in cells.items()}
        usage["mean_max_clip"] = _predicted_class_usage(index[names["mean_max"]][task])
        factorial[task] = {"effects": effects, "test_prediction_concentration": usage}
    return {
        "benchmark_setting": {"pooling": "mean", "grad_clip": 1.0},
        "comparisons_to_benchmark": contrasts,
        "factorial": factorial,
        "interaction_definition": "(mean_clip - mean_noclip) - (last_clip - last_noclip), computed within seed",
    }


def paired_ablations(index, meld_diagnostics):
    """Build five study sections with ablated-minus-baseline deltas in score units."""
    studies = {name: _compare_runs(index, "benchmark", name)
               for name in ("unweighted", "meld_context", "eeg_baseline", "svm_tune")}
    task = "meld/utterance"
    for model, item in studies["unweighted"]["tasks"][task].items():
        baseline = _class_recalls(index["benchmark"][task], model)
        ablated = _class_recalls(index["unweighted"][task], model)
        item["per_class_recall"] = {label: paired_metric(baselines, ablated[label])
                                    for label, baselines in baseline.items()}
    for model, item in studies["meld_context"]["tasks"][task].items():
        for subset in ("hey", "short_utterances"):
            by_seed = meld_diagnostics[subset]["models"][model]["per_seed"]
            item[subset] = {
                metric: paired_metric(
                    {int(seed): row["context_0"][metric] for seed, row in by_seed.items()},
                    {int(seed): row["context_2"][metric] for seed, row in by_seed.items()},
                ) for metric in ("accuracy", "macro_f1")
            }
    studies["bilstm_pooling"] = _pooling_analysis(index)
    for task, tuned in index["svm_tune"].items():
        baseline = index["benchmark"][task]
        item = studies["svm_tune"]["tasks"][task]["svm"]
        item["regularization_by_seed"] = {
            str(seed): {"fixed_c": baseline[seed][1]["svm_info"]["svm_best_c"],
                        "selected_c": manifest["svm_info"]["svm_best_c"],
                        "selected_dev_macro_f1": manifest["svm_info"]["svm_dev_macro_f1"]}
            for seed, (_, manifest, _) in sorted(tuned.items())
        }
        item["model_rankings"] = svm_rankings(baseline, tuned)
    return studies


def _training_group(runs, model):
    by_epoch = defaultdict(list)
    per_seed = {}
    for seed, (folder, _, metrics) in sorted(runs.items()):
        history = folder / f"{model}_history.csv"
        with history.open(encoding="utf-8-sig", newline="") as stream:
            rows = [(int(r["epoch"]), float(r["train_loss"]), float(r["dev_macro_f1"]))
                    for r in csv.DictReader(stream)]
        if not rows or [r[0] for r in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f"Missing or nonconsecutive epochs in {history}")
        best_epoch, _, best_dev = max(rows, key=lambda r: r[2])
        recorded = metrics[model]
        if (best_epoch != recorded["best_epoch"] or
                not math.isclose(best_dev, recorded["best_dev_macro_f1"], abs_tol=1e-12, rel_tol=0)):
            raise ValueError(f"Best epoch or development score disagrees with metrics.csv in {history}")
        for epoch, loss, dev in rows:
            by_epoch[epoch].append((loss, dev))
        per_seed[str(seed)] = {
            "best_epoch": best_epoch, "epochs_run": len(rows), "best_dev_macro_f1": best_dev,
            "test_macro_f1": recorded["macro_f1"], "dev_minus_test_macro_f1": best_dev - recorded["macro_f1"],
        }
    epochs = []
    for epoch, pairs in sorted(by_epoch.items()):
        loss, dev = zip(*pairs)
        epochs.append({"epoch": epoch, "n": len(pairs), "train_loss": _stats(loss), "dev_macro_f1": _stats(dev)})
    best_counts = Counter(row["best_epoch"] for row in per_seed.values())
    return {"epochs": epochs, "per_seed": per_seed,
            "best_epoch_counts": {str(epoch): count for epoch, count in sorted(best_counts.items())},
            "dev_minus_test_macro_f1": _stats(row["dev_minus_test_macro_f1"] for row in per_seed.values())}


def training_dynamics(index):
    """Average observed epochs across surviving seeds without padding early-stopped fits."""
    by_variant = {}
    for variant, tasks in index.items():
        for task, runs in tasks.items():
            models = [m for m in next(iter(runs.values()))[2] if m != "svm"]
            if models:
                by_variant.setdefault(variant, {})[task] = {m: _training_group(runs, m) for m in models}
    return {"variants": by_variant, "epoch_aggregation": "Sample means and SDs over n seeds reaching each epoch",
            "gap_definition": "Best development Macro-F1 minus restored-checkpoint test Macro-F1"}
