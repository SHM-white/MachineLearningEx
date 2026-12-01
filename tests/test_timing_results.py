"""Check that timing comparisons use matched workloads and actual epochs."""

import csv
import json

import pytest

from timing_results import write_timing_summary


def make_timing_run(root, device, elapsed, epochs):
    directory = root / device
    directory.mkdir()
    models = ["cnn", "lstm", "transformer"]
    sizes = {"train": 1, "dev": 1, "test": 1}
    run = {
        "dataset": "deap", "target": "valence", "seed": 42,
        "classes": ["low"], "sizes": sizes, "sources": ["deap.zip"],
        "class_counts": {part: {"low": 1} for part in sizes},
        "models": models, "model_params": dict.fromkeys(models, 120),
        "device": device, "requested_device": device,
        "device_name": "Intel(R) Arc(TM) B580 Graphics" if device == "xpu" else "CPU",
        "model_devices": dict.fromkeys(models, device), "threads": 4,
        "epochs": 25, "batch_size": 64, "learning_rate": 0.001, "patience": 5,
        "class_weighting": True, "pooling": "mean", "grad_clip": 1.0,
        "context_window": 0, "max_seq_len": 30, "eeg_baseline": False, "svm_tune": False,
        "svm_info": None, "versions": {"torch": "2.11.0+xpu"},
    }
    (directory / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (directory / "splits.csv").write_text(
        "split,sample,group,label\ntrain,a,A,low\ndev,b,B,low\ntest,c,C,low\n",
        encoding="utf-8-sig",
    )
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as metrics:
        writer = csv.writer(metrics)
        writer.writerow(["model", "accuracy", "macro_f1", "weighted_f1", "best_epoch",
                         "best_dev_macro_f1", "elapsed_seconds"])
        for model in models:
            writer.writerow([model, 1.0, 1.0, 1.0, 1, 1.0, elapsed])
            with (directory / f"{model}_history.csv").open("w", newline="", encoding="utf-8-sig") as history:
                epochs_writer = csv.writer(history)
                epochs_writer.writerow(["epoch", "train_loss", "dev_macro_f1"])
                epochs_writer.writerows((epoch, 0.1, 1.0) for epoch in range(1, epochs + 1))
    return directory


def test_timing_compares_elapsed_and_per_epoch_separately(tmp_path):
    cpu = make_timing_run(tmp_path, "cpu", elapsed=24.25, epochs=4)
    xpu = make_timing_run(tmp_path, "xpu", elapsed=6.125, epochs=2)
    write_timing_summary(tmp_path, [(cpu, xpu)])
    with (tmp_path / "timing_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["model"] for row in rows} == {"cnn", "lstm", "transformer"}
    for row in rows:
        assert int(row["cpu_num_epochs_run"]) == 4
        assert int(row["xpu_num_epochs_run"]) == 2
        assert float(row["cpu_elapsed_seconds"]) == 24.25
        assert float(row["xpu_elapsed_seconds"]) == 6.125
        assert float(row["cpu_seconds_per_epoch"]) == 24.25 / 4
        assert float(row["xpu_seconds_per_epoch"]) == 6.125 / 2
        assert float(row["elapsed_speedup"]) == pytest.approx(24.25 / 6.125)
        assert float(row["per_epoch_speedup"]) == pytest.approx((24.25 / 4) / (6.125 / 2))
    assert (tmp_path / "timing_summary.json").is_file()


@pytest.mark.parametrize("mismatch", ["split", "model_params"])
def test_timing_rejects_incomparable_runs(tmp_path, mismatch):
    cpu = make_timing_run(tmp_path, "cpu", elapsed=24.25, epochs=4)
    xpu = make_timing_run(tmp_path, "xpu", elapsed=6.125, epochs=2)
    if mismatch == "split":
        path = xpu / "splits.csv"
        path.write_text(path.read_text(encoding="utf-8-sig").replace("test,c,", "test,other,"),
                        encoding="utf-8-sig")
    else:
        path = xpu / "run.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        run["model_params"]["lstm"] += 1
        path.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError):
        write_timing_summary(tmp_path, [(cpu, xpu)])
