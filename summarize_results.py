"""Summarize completed experiment directories using one observation per model and run."""

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple


class Group(NamedTuple):
    """Experiment settings that must match before aggregating model scores."""

    dataset: str
    target: str
    model: str
    class_weighting: bool
    pooling: str
    grad_clip: float
    context_window: int
    eeg_baseline: bool
    svm_tune: bool


METRICS = ("accuracy", "macro_f1", "weighted_f1", "elapsed_seconds")
FILES = {"run.json", "metrics.csv", "splits.csv"}
PENDING_PREFIX = ".pending-"
COLUMNS = (*Group._fields, "n", *(f"{m}_{s}" for m in METRICS for s in ("mean", "std")))


def _group(run: dict, model: str) -> Group:
    """Recover the actual pooling and disabled ablations when reading legacy runs."""
    legacy_pooling = {"lstm": "last", "svm": "n/a"}.get(model, "mean")
    group = Group(run["dataset"], run["target"], model, run["class_weighting"],
                  run.get("pooling", legacy_pooling), run.get("grad_clip", 0.0),
                  run.get("context_window", 0), run.get("eeg_baseline", False),
                  run.get("svm_tune", False))
    if not all(isinstance(v, str) and v for v in (group.dataset, group.target)):
        raise ValueError("invalid dataset or target")
    if not all(isinstance(v, bool) for v in (group.class_weighting, group.eeg_baseline, group.svm_tune)):
        raise ValueError("invalid ablation flag")
    if group.pooling not in ("mean", "mean_max", "last", "n/a"):
        raise ValueError("invalid pooling")
    if not math.isfinite(group.grad_clip) or group.grad_clip < 0:
        raise ValueError("invalid grad_clip")
    if not isinstance(group.context_window, int) or group.context_window < 0:
        raise ValueError("invalid context_window")
    return group


def _read_run(directory: Path) -> dict[Group, tuple[float, ...]]:
    """Validate a whole run before admitting any of its model rows."""
    run = json.loads((directory / "run.json").read_text(encoding="utf-8-sig"))
    models = run["models"]
    if not isinstance(models, list) or not models or not all(isinstance(m, str) and m for m in models):
        raise ValueError("expected a nonempty models list")
    with (directory / "splits.csv").open(encoding="utf-8-sig", newline="") as stream:
        sizes = Counter(row["split"] for row in csv.DictReader(stream))
    if set(sizes) != {"train", "dev", "test"} or sizes != run.get("sizes", sizes):
        raise ValueError("splits.csv is incomplete or inconsistent with run.json")

    rows = {}
    with (directory / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            model = row["model"]
            if model in rows:
                raise ValueError(f"duplicate metric row for {model}")
            values = tuple(float(row[m]) for m in METRICS)
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"nonfinite metrics for {model}")
            rows[model] = values
    if sorted(rows) != sorted(models):
        raise ValueError(f"expected metrics for {models}, found {list(rows)}")
    return {_group(run, model): values for model, values in rows.items()}


def summarize_results(root: Path | str) -> tuple[list[dict], dict[Path, str]]:
    """Return grouped means/sample SDs and the reasons incomplete directories were skipped."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"results root is not a directory: {root}")
    groups = defaultdict(list)
    skipped = {}
    for dirname, directories, filenames in os.walk(root):
        # The driver publishes a verified run only after main.py exits successfully.
        directories[:] = [name for name in directories if not name.startswith(PENDING_PREFIX)]
        found = FILES.intersection(filenames)
        if not found:
            continue
        directory = Path(dirname)
        if missing := FILES - found:
            skipped[directory] = "missing " + ", ".join(sorted(missing))
            continue
        try:
            rows = _read_run(directory)
        except (KeyError, ValueError, TypeError, OSError, csv.Error) as exc:
            skipped[directory] = str(exc)
            continue
        for group, values in rows.items():
            groups[group].append(values)

    summary = []
    for group, observations in sorted(groups.items()):
        row = dict(group._asdict(), n=len(observations))
        for metric, values in zip(METRICS, zip(*observations)):
            row[f"{metric}_mean"] = mean(values)
            row[f"{metric}_std"] = stdev(values) if len(values) > 1 else 0.0
        summary.append(row)
    return summary, skipped


def write_summary(rows: list[dict], csv_path: Path, json_path: Path | None = None) -> None:
    """Write grouped statistics using the same schema for all stages."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    if json_path:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Write the CSV and optional JSON, reporting skipped directories on stderr."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="root containing experiment directories")
    parser.add_argument("--csv", type=Path, default=Path("summary.csv"), help="CSV output (default: summary.csv)")
    parser.add_argument("--json", type=Path, help="optional JSON output")
    args = parser.parse_args(argv)
    if args.json and args.json.resolve() == args.csv.resolve():
        parser.error("CSV and JSON outputs need distinct paths")
    try:
        rows, skipped = summarize_results(args.root)
        for directory, reason in sorted(skipped.items()):
            print(f"Skipping {directory}: {reason}", file=sys.stderr)
        write_summary(rows, args.csv, args.json)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Wrote {len(rows)} groups to {args.csv}. Skipped {len(skipped)} run directories.")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
