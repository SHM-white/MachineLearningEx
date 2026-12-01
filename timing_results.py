"""Compare paired CPU and XPU runs using their recorded split files and epoch histories."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def _csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _split_digest(folder: Path, sizes: dict) -> str:
    """Hash split membership, sample order, groups and labels independent of CSV quoting."""
    rows = [(r["split"], r["sample"], r["group"], r["label"])
            for r in _csv_rows(folder / "splits.csv")]
    if set(sizes) != {"train", "dev", "test"} or Counter(r[0] for r in rows) != sizes:
        raise ValueError(f"{folder}: split membership counts disagree with run.json")
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _elapsed_times(folder: Path, models: list[str]) -> dict[str, float]:
    rows = _csv_rows(folder / "metrics.csv")
    if Counter(r["model"] for r in rows) != Counter(models):
        raise ValueError(f"{folder}: expected one elapsed time per requested model")
    elapsed = {r["model"]: float(r["elapsed_seconds"]) for r in rows}
    if not all(math.isfinite(t) and t > 0 for t in elapsed.values()):
        raise ValueError(f"{folder}: elapsed times must be positive and finite")
    return elapsed


def _epochs_run(folder: Path, model: str, limit: int) -> int:
    epochs = [int(r["epoch"]) for r in _csv_rows(folder / f"{model}_history.csv")]
    if not 1 <= len(epochs) <= limit or epochs != list(range(1, len(epochs) + 1)):
        raise ValueError(f"{folder}: invalid {model} epoch history")
    return len(epochs)


def _compare(cpu_dir: Path, xpu_dir: Path) -> list[dict]:
    cpu, xpu = (json.loads((p / "run.json").read_text(encoding="utf-8-sig"))
                for p in (cpu_dir, xpu_dir))
    # Control all training settings, source data and library versions across devices.
    for key in ("dataset", "target", "seed", "models", "classes", "versions", "sources",
                "sizes", "threads", "epochs", "batch_size", "learning_rate", "patience",
                "class_weighting", "pooling", "grad_clip", "context_window", "max_seq_len",
                "eeg_baseline", "svm_tune"):
        if cpu[key] != xpu[key]:
            raise ValueError(f"{cpu_dir} vs {xpu_dir}: different {key}")
    models = cpu["models"]
    if sorted(models) != ["cnn", "lstm", "transformer"] or cpu["seed"] != 42:
        raise ValueError("Timing comparisons require CNN, LSTM and Transformer at seed 42")
    for backend, run in (("cpu", cpu), ("xpu", xpu)):
        if (run["device"] != backend or run["requested_device"] != backend
                or run["model_devices"] != dict.fromkeys(models, backend)):
            raise ValueError(f"Expected all three timing models to run on {backend}")

    digest = _split_digest(cpu_dir, cpu["sizes"])
    if digest != _split_digest(xpu_dir, xpu["sizes"]):
        raise ValueError(f"{cpu_dir} vs {xpu_dir}: ordered splits differ")
    elapsed_cpu = _elapsed_times(cpu_dir, models)
    elapsed_xpu = _elapsed_times(xpu_dir, models)
    rows = []
    for model in models:
        count = cpu["model_params"][model]
        if type(count) is not int or count <= 0 or xpu["model_params"][model] != count:
            raise ValueError(f"{model}: invalid or different trainable parameter counts")
        cpu_epochs = _epochs_run(cpu_dir, model, cpu["epochs"])
        xpu_epochs = _epochs_run(xpu_dir, model, xpu["epochs"])
        cpu_seconds, xpu_seconds = elapsed_cpu[model], elapsed_xpu[model]
        cpu_per_epoch, xpu_per_epoch = cpu_seconds / cpu_epochs, xpu_seconds / xpu_epochs
        rows.append(dict(
            dataset=cpu["dataset"], target=cpu["target"], seed=cpu["seed"], model=model,
            cpu_device_name=cpu["device_name"], xpu_device_name=xpu["device_name"],
            model_params=count, split_sha256=digest,
            cpu_elapsed_seconds=cpu_seconds, xpu_elapsed_seconds=xpu_seconds,
            cpu_num_epochs_run=cpu_epochs, xpu_num_epochs_run=xpu_epochs,
            cpu_seconds_per_epoch=cpu_per_epoch, xpu_seconds_per_epoch=xpu_per_epoch,
            elapsed_speedup=cpu_seconds / xpu_seconds, per_epoch_speedup=cpu_per_epoch / xpu_per_epoch,
        ))
    return rows


def write_timing_summary(output: Path, pairs: list[tuple[Path, Path]]) -> list[dict]:
    """Validate each (CPU, XPU) run pair and write the unrounded ratios as CSV and JSON.

    The per-epoch metric amortizes the full model timer, including initialization,
    training, validation and test inference, over the number of completed epochs.
    """
    rows = [row for cpu, xpu in pairs for row in _compare(cpu, xpu)]
    if not rows:
        raise ValueError("At least one paired timing experiment is required")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "timing_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "timing_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return rows
