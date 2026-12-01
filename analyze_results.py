"""Build the Round 3 report and its per-model experiment ledger from saved observations."""

import argparse
import csv
import io
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile
from typing import NamedTuple

from main import parse_args
from models import MODELS
from run_experiments import PROJECT, SEEDS, TASKS, TIMING_TASKS, ablation_matrix
from summarize_results import COLUMNS, Group, METRICS, PENDING_PREFIX, _group, summarize_results
from timing_results import _compare, _split_digest


class Run(NamedTuple):
    path: Path
    manifest: dict
    metrics: dict


def read_json(path):
    def invalid(value):
        raise ValueError(f"{path}: invalid JSON number {value}")
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=invalid)


def read_scope(root):
    """Index by task and seed. Duplicate seeds or incomplete published runs invalidate a scope."""
    tasks = {}
    for manifest in sorted(root.glob("*/*/*/run.json")):
        directory = manifest.parent
        if any(p.startswith(PENDING_PREFIX) for p in directory.relative_to(root).parts):
            continue
        info = read_json(manifest)
        task = f"{info['dataset']}/{info['target']}"
        if directory.parent != root / task:
            raise ValueError(f"{directory}: task path disagrees with manifest")
        metrics = {}
        with (directory / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                model = row["model"]
                if model in metrics:
                    raise ValueError(f"{directory}: duplicate {model} metric")
                values = {k: float(row[k]) if row[k] else None for k in (*METRICS, "best_dev_macro_f1")}
                values["best_epoch"] = int(row["best_epoch"]) if row["best_epoch"] else None
                if any(v is None or not math.isfinite(v) for v in (values[k] for k in METRICS)):
                    raise ValueError(f"{directory}: invalid performance or elapsed time")
                if model != "svm" and (values["best_epoch"] is None or values["best_dev_macro_f1"] is None):
                    raise ValueError(f"{directory}: missing {model} checkpoint metrics")
                metrics[model] = values
        if Counter(metrics.keys()) != Counter(info["models"]):
            raise ValueError(f"{directory}: models disagree with metrics")
        seeds = tasks.setdefault(task, {})
        if info["seed"] in seeds:
            raise ValueError(f"{directory}: duplicate seed for {task}")
        seeds[info["seed"]] = Run(directory, info, metrics)
    return tasks


def describe(per_seed):
    """Describe available seed observations with sample SD and preserve missingness."""
    values = [v for v in per_seed.values() if v is not None]
    return dict(n=len(values), mean=mean(values) if values else None,
                std=(stdev(values) if len(values) > 1 else 0.0) if values else None,
                min=min(values, default=None), max=max(values, default=None), per_seed=per_seed)


def benchmark_summary(tasks):
    summary = {}
    for task, runs in sorted(tasks.items()):
        models = {}
        for model in MODELS:
            metrics = {k: describe({seed: run.metrics[model][k] for seed, run in sorted(runs.items())})
                       for k in (*METRICS, "best_epoch", "best_dev_macro_f1")}
            metrics["model_params"] = describe({seed: run.manifest["model_params"][model]
                                                for seed, run in sorted(runs.items())})
            models[model] = metrics
        best = max(m["macro_f1"]["mean"] for m in models.values())
        summary[task] = {"models": models, "best_models_by_macro_f1":
                         [model for model, m in models.items() if m["macro_f1"]["mean"] == best]}
    return summary


def require_keys(actual, expected, location):
    if set(actual) != set(expected):
        raise ValueError(f"{location}: missing {set(expected) - set(actual)}, "
                         f"unexpected {set(actual) - set(expected)}")


CONTROL_FIELDS = ("requested_device", "threads", "epochs", "batch_size", "learning_rate", "patience",
                  "sources", "classes", "sizes", "class_counts")


def validate_matrix(index):
    """Check actual run settings, library builds, split order and model-specific controls."""
    benchmark = index["benchmark"]
    require_keys(benchmark, ["/".join(t) for t in TASKS.values()], "benchmark tasks")
    digests = {}
    for task, seeds in benchmark.items():
        require_keys(seeds, SEEDS[:3] if task == "meld/utterance" else SEEDS, task)
        for seed, (folder, info, metrics) in seeds.items():
            require_keys(metrics, MODELS, folder)
            if (info["device"] != "xpu" or info["requested_device"] != "xpu" or
                    info["versions"]["torch"] != "2.11.0+xpu" or
                    info["model_devices"] != {m: "cpu" if m == "svm" else "xpu" for m in metrics} or
                    (info["pooling"], info["grad_clip"], info["class_weighting"], info["eeg_baseline"],
                     info["context_window"], info["svm_tune"]) != ("mean", 1.0, True, False, 0, False)):
                raise ValueError(f"{folder}: unexpected benchmark control")
            digests[task, seed] = _split_digest(folder, info["sizes"])

    planned = defaultdict(lambda: defaultdict(set))
    for variant, experiment in ablation_matrix():
        task, seed = f"{experiment.dataset}/{experiment.target}", experiment.seed
        planned[variant][task].add(seed)
        try:
            folder, info, metrics = index[variant][task][seed]
        except KeyError as exc:
            raise ValueError(f"Missing {variant} {task} seed {seed}") from exc
        control = benchmark[task][seed].manifest
        require_keys(metrics, experiment.models, folder)
        for key in CONTROL_FIELDS:
            if info[key] != control[key]:
                raise ValueError(f"{folder}: paired {key} differs from benchmark")
        opts = parse_args(["--dataset", experiment.dataset, *experiment.flags])
        settings = {key: getattr(opts, key) for key in ("pooling", "grad_clip", "context_window",
                                                       "eeg_baseline", "svm_tune")}
        settings["class_weighting"] = not opts.unweighted
        settings["model_devices"] = {model: control["model_devices"][model] for model in metrics}
        neural = set(metrics) != {"svm"}
        settings["device"] = "xpu" if neural else "cpu"
        settings["versions"] = {k: v for k, v in control["versions"].items() if neural or k != "torch"}
        if neural:
            settings["device_name"] = control["device_name"]
            settings["max_seq_len"] = control["max_seq_len"]
        if not info["svm_tune"] and "svm" in metrics:
            if info["svm_info"]["svm_best_c"] != control["svm_info"]["svm_best_c"]:
                raise ValueError(f"{folder}: untuned SVM regularization changed")
        for key, value in settings.items():
            if info[key] != value:
                raise ValueError(f"{folder}: {key} is {info[key]!r}, expected {value!r}")
        if digests[task, seed] != _split_digest(folder, info["sizes"]):
            raise ValueError(f"{folder}: ordered split/sample/group/label rows differ from benchmark")
    require_keys(index, {"benchmark", *planned}, "variants")
    for variant, tasks in planned.items():
        require_keys(index[variant], tasks, variant)
        for task, seeds in tasks.items():
            require_keys(index[variant][task], seeds, f"{variant}/{task}")


def summary_key(row):
    return Group(**{k: row[k] for k in Group._fields})


def check_summary(root, computed):
    """Reconcile every saved JSON/CSV group (all metrics and SDs) against observations."""
    rows, skipped = summarize_results(root)
    if skipped:
        raise ValueError(f"{root}: skipped incomplete runs {skipped}")
    saved_rows = read_json(root / "summary.json")
    expected = {summary_key(row): row for row in rows}
    saved = {summary_key(row): row for row in saved_rows}
    if len(saved) != len(saved_rows) or expected != saved:
        raise ValueError(f"{root}: summary.json disagrees with raw results")
    require_keys(computed, expected, root)
    for group, stats in computed.items():
        row = saved[group]
        for name in METRICS:
            if (stats[name]["n"] != row["n"] or
                any(not math.isclose(stats[name][k], row[f"{name}_{k}"], rel_tol=1e-12, abs_tol=1e-14)
                    for k in ("mean", "std"))):
                raise ValueError(f"{root}: {group}/{name} report and summary disagree")
    with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{root}: wrong summary CSV header")
        csv_rows = Counter(tuple(row[k] for k in COLUMNS) for row in reader)
    if csv_rows != Counter(tuple(str(row[k]) for k in COLUMNS) for row in saved_rows):
        raise ValueError(f"{root}: summary.csv disagrees with summary.json")
    return {"groups": len(rows), "model_observations": sum(r["n"] for r in rows),
            "skipped_incomplete_runs": 0}


def ablated_summary_stats(index, comparisons, controls):
    """Check ablated score columns as they appear in the report, including paired controls."""
    by_group = {}
    for variant, tasks in index.items():
        if variant == "benchmark":
            continue
        if variant.startswith("bilstm_pooling/"):
            contrast = comparisons["bilstm_pooling"]["comparisons_to_benchmark"][variant.split("/")[1]]
        else:
            contrast = comparisons[variant]
        for task, seeds in tasks.items():
            first = next(iter(seeds.values()))
            for model in first.metrics:
                group = _group(first.manifest, model)
                values = {}
                for metric in ("accuracy", "macro_f1", "weighted_f1"):
                    pair = contrast["tasks"][task][model][metric]
                    control = controls[task]["models"][model][metric]
                    if any(not math.isclose(pair["baseline"][k], control[k], abs_tol=1e-14)
                           for k in ("mean", "std")):
                        raise ValueError(f"{task}/{model}/{metric}: inconsistent paired control")
                    expected_delta = pair["ablated"]["mean"] - control["mean"]
                    if not math.isclose(pair["paired_delta"]["mean"], expected_delta, abs_tol=1e-14):
                        raise ValueError(f"{task}/{model}/{metric}: inconsistent paired delta")
                    values[metric] = dict(pair["ablated"], n=pair["n"])
                values["elapsed_seconds"] = describe({s: r.metrics[model]["elapsed_seconds"]
                                                      for s, r in seeds.items()})
                by_group[group] = values
    return by_group


def checked_timing(root):
    index = {device: read_scope(root / device) for device in ("cpu", "xpu")}
    expected_tasks = ["/".join(TASKS[t]) for t in TIMING_TASKS]
    for device, tasks in index.items():
        require_keys(tasks, expected_tasks, f"timing/{device}")
        for task, runs in tasks.items():
            require_keys(runs, [42], f"timing/{device}/{task}")
    raw = [row for task in expected_tasks for row in _compare(index["cpu"][task][42].path,
                                                               index["xpu"][task][42].path)]
    saved = read_json(root / "timing_summary.json")
    if sorted(saved, key=timing_key) != sorted(raw, key=timing_key):
        raise ValueError(f"{root}: timing_summary.json disagrees with paired measurements")
    return saved, index


def timing_key(row):
    return row["dataset"], row["target"], row["model"]


def build_report(root, dataset_root):
    from analysis_comparisons import paired_ablations, training_dynamics
    from analysis_datasets import analyze_datasets
    from analysis_errors import audit_predictions, benchmark_errors, meld_context_diagnostics
    from analysis_ledger import build_ledger

    benchmark, ablations = root / "benchmark", root / "ablations"
    index = {"benchmark": read_scope(benchmark)}
    for variant in dict.fromkeys(name for name, _ in ablation_matrix()):
        index[variant] = read_scope(ablations / variant)
    validate_matrix(index)
    for tasks in index.values():
        for runs in tasks.values():
            for run in runs.values():
                audit_predictions(*run)
    summary = benchmark_summary(index["benchmark"])
    controls = {_group(next(iter(seeds.values())).manifest, model): summary[task]["models"][model]
                for task, seeds in index["benchmark"].items() for model in MODELS}
    benchmark_check = check_summary(benchmark, controls)
    hardware, timing_index = checked_timing(root / "timing")
    errors = benchmark_errors(benchmark)
    diagnostics = meld_context_diagnostics(benchmark, ablations / "meld_context", dataset_root=dataset_root)
    errors["meld_context_diagnostics"] = diagnostics
    paired = paired_ablations(index, diagnostics)
    paired["meld_context"]["input_definition"] = (
        "Prepend the text of up to two earlier turns from the same dialogue to the unchanged "
        "current turn, separated by spaces. No speaker labels or turn markers are added. Both "
        "neural arms have an 80-token cap. Context inputs retain the suffix to prioritize "
        "the current turn. SVM uses the entire text for TF-IDF.")
    by_group = ablated_summary_stats(index, paired, summary)
    ablation_check = check_summary(ablations, by_group)
    overview, group_analysis = analyze_datasets(benchmark, dataset_root)
    fields, ledger = build_ledger(root, index, timing_index)
    report = dict(
        schema_version=1, datasets_overview=overview, benchmark_summary=summary,
        per_class_and_confusions=errors, cross_group_analysis=group_analysis, ablations=paired,
        training_dynamics=training_dynamics(index), hardware_timing=hardware,
        provenance={"benchmark": "benchmark/", "ablations": "ablations/", "timing": "timing/",
                    "seed_dispersion": "Sample standard deviation across seed observations (ddof=1).",
                    "score_units": "Accuracy, F1 and recall deltas use the 0–1 scale; multiply by 100 for percentage points.",
                    "legacy": "Historical runs are identified in the CSV ledger."},
        legacy={"ledger_model_rows": sum(r["实验分组"] == "legacy" for r in ledger),
                "source": "Legacy directories listed in the CSV. Historical metrics excluded from all study sections."},
        verification={"benchmark": benchmark_check, "ablations": ablation_check,
                      "timing_rows_recomputed": len(hardware), "ordered_paired_splits_match": True,
                      "predictions_and_confusions_recomputed": True, "ledger_model_rows": len(ledger)})
    return report, fields, ledger


def publish(path, encoding, write):
    """Replace only after a complete write in the destination directory."""
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding=encoding, newline="") as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=PROJECT / "results")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT / "dataset")
    parser.add_argument("--check", action="store_true", help="verify the saved report and ledger without writing")
    args = parser.parse_args(argv)
    root = args.results_root.resolve()
    report, fields, ledger = build_report(root, args.dataset_root.resolve())
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(ledger)
    csv_path, json_path = root / "课设实验汇总.csv", root / "report_data.json"
    if not args.check:
        publish(csv_path, "utf-8-sig", lambda stream: stream.write(buffer.getvalue()))
        publish(json_path, "utf-8", lambda stream: stream.write(encoded))
    if read_json(json_path) != json.loads(encoded):
        raise ValueError(f"{json_path}: saved report disagrees with recomputed metrics")
    if csv_path.read_bytes() != buffer.getvalue().encode("utf-8-sig"):
        raise ValueError(f"{csv_path}: saved ledger disagrees with experiment sources")
    print(json.dumps(report["verification"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
