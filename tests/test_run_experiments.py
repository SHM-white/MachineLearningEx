"""Exercise resume and preview through the experiment driver's public interface."""

import csv
import json
import shutil

import pytest

import run_experiments as driver
from summarize_results import summarize_results


@pytest.fixture
def benchmark_run(tmp_path, monkeypatch):
    source = tmp_path / "MELD"
    source.mkdir()
    monkeypatch.setattr(driver, "sources_for", lambda dataset: [source])
    experiment = driver.Experiment("meld", "utterance", ("svm", "cnn", "lstm", "transformer"), 42, "xpu")
    root = tmp_path / "results" / "benchmark"
    folder = root / "meld" / "utterance" / "seed-42-existing"
    folder.mkdir(parents=True)
    run = dict(experiment.config(), sizes={"train": 1, "dev": 1, "test": 1})
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (folder / "splits.csv").write_text(
        "split,sample,group,label\ntrain,a,A,neutral\ndev,b,B,neutral\ntest,c,C,neutral\n",
        encoding="utf-8-sig",
    )
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "accuracy", "macro_f1", "weighted_f1", "elapsed_seconds"])
        writer.writerows((model, 0.6, 0.5, 0.6, 1.25) for model in experiment.models)
    return root, folder, experiment


@pytest.mark.parametrize("flag,value", [
    ("class_weighting", False), ("grad_clip", 0.0), ("seed", 17), ("pooling", "last"),
    ("device", "cpu"), ("models", ["cnn", "lstm", "transformer"]), ("sources", ["other"]),
])
def test_resume_rejects_changed_run_configuration(benchmark_run, flag, value):
    root, folder, experiment = benchmark_run
    assert driver.find_completed(root, experiment) == folder
    path = folder / "run.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    run[flag] = value
    path.write_text(json.dumps(run), encoding="utf-8")
    assert driver.find_completed(root, experiment) is None


def test_resume_rejects_partial_metric_rows(benchmark_run):
    root, folder, experiment = benchmark_run
    path = folder / "metrics.csv"
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8-sig")
    assert driver.find_completed(root, experiment) is None


def test_resume_recognizes_original_token_limit_and_rejects_changed_context_cap(benchmark_run):
    root, folder, experiment = benchmark_run
    manifest = folder / "run.json"
    config = json.loads(manifest.read_text(encoding="utf-8"))
    config.pop("text_max_len", None)
    config["max_seq_len"] = 80
    manifest.write_text(json.dumps(config), encoding="utf-8")
    assert driver.find_completed(root, experiment) == folder

    config.update(context_window=2, max_seq_len=160)
    manifest.write_text(json.dumps(config), encoding="utf-8")
    old = driver.Experiment("meld", "utterance", experiment.models, 42, "xpu", ("--context-window", "2"))
    controlled = driver.Experiment("meld", "utterance", experiment.models, 42, "xpu",
                                   ("--context-window", "2", "--text-max-len", "80"))
    assert driver.find_completed(root, old) == folder
    assert driver.find_completed(root, controlled) is None
    assert "context_text_only" not in controlled.config()
    raw = driver.Experiment("meld", "utterance", experiment.models, 42, "xpu",
                            (*controlled.flags, "--context-text-only"))
    config.update(text_max_len=80, max_seq_len=80, context_text_only=True)
    manifest.write_text(json.dumps(config), encoding="utf-8")
    assert driver.find_completed(root, controlled) is None
    assert driver.find_completed(root, raw) == folder


def test_dry_run_previews_skips_and_force_without_writing(benchmark_run, capsys):
    root, _, _ = benchmark_run
    files_before = {file: file.read_bytes() for file in root.rglob("*") if file.is_file()}
    args = ["benchmark", "--tasks", "meld", "--seeds", "42", "73", "--dry-run"]
    assert driver.main(args, results_root=root.parent) == 0
    preview = capsys.readouterr().out
    assert "[SKIP]" in preview and "[RUN]" in preview
    assert driver.main([*args, "--force"], results_root=root.parent) == 0
    assert "[FORCE]" in capsys.readouterr().out
    assert {file: file.read_bytes() for file in root.rglob("*") if file.is_file()} == files_before


@pytest.mark.parametrize("seconds,expected", [
    (120.0, {17, 42, 73, 101, 202}),
    (120.001, {17, 42, 73}),
])
def test_pilot_threshold_changes_only_meld_seed_budget(benchmark_run, capsys, seconds, expected):
    root, folder, _ = benchmark_run
    (folder / "wall_time.json").write_text(json.dumps({"wall_seconds": seconds}), encoding="utf-8")
    assert driver.main(["benchmark", "--tasks", "meld", "ravdess", "--dry-run"],
                       results_root=root.parent) == 0
    lines = capsys.readouterr().out.splitlines()
    for task, seeds in (("meld/utterance", expected), ("ravdess/speech", {17, 42, 73, 101, 202})):
        observed = [int(line.split("seed=")[1].split()[0]) for line in lines if task in line]
        assert sorted(observed) == sorted(seeds)


@pytest.mark.parametrize("wall", [None, {"wall_seconds": -3}])
def test_adaptive_pilot_remeasures_missing_or_invalid_wall(benchmark_run, capsys, wall):
    root, folder, _ = benchmark_run
    if wall is not None:
        (folder / "wall_time.json").write_text(json.dumps(wall), encoding="utf-8")
    assert driver.main(["benchmark", "--tasks", "meld", "--dry-run"], results_root=root.parent) == 0
    assert "[REMEASURE]" in capsys.readouterr().out


def test_unpublished_staged_runs_are_excluded_from_summary(benchmark_run):
    root, folder, _ = benchmark_run
    staged = folder.parent / ".pending-000000000abc" / "meld" / "utterance"
    staged.mkdir(parents=True)
    shutil.copytree(folder, staged / "complete")
    incomplete = staged / "interrupted"
    incomplete.mkdir()
    (incomplete / "metrics.csv").touch()
    rows, skipped = summarize_results(root)
    assert skipped == {}
    assert len(rows) == 4 and all(row["n"] == 1 for row in rows)


def test_ablations_dry_run_matches_the_full_controlled_matrix(tmp_path, monkeypatch):
    root = tmp_path / "results"
    monkeypatch.setattr(driver, "sources_for", lambda dataset: [tmp_path / dataset])
    observed = {}

    def capture(directory, experiment, *, dry_run, force, require_diagnostics):
        assert dry_run and not force and require_diagnostics
        variant = directory.relative_to(root / "ablations").as_posix()
        key = (variant, experiment.dataset, experiment.target, experiment.seed)
        assert key not in observed
        observed[key] = experiment.config()

    monkeypatch.setattr(driver, "run_experiment", capture)
    assert driver.main(["--stage", "ablations", "--dry-run"], results_root=root) == 0
    assert not root.exists()

    all_models = ("svm", "cnn", "lstm", "transformer")
    meld = [("meld", "utterance")]
    ravdess = [("ravdess", "speech"), ("ravdess-song", "song")]
    eeg = [(dataset, target) for dataset in ("deap", "dreamer") for target in ("valence", "arousal")]
    controls = [
        ("unweighted", meld, all_models, {"class_weighting": False}),
        ("meld_context", meld, all_models, {"context_window": 2, "text_max_len": 80, "context_text_only": True}),
        ("eeg_baseline", eeg, all_models, {"eeg_baseline": True}),
        ("svm_tune", meld + ravdess + eeg, ("svm",), {"svm_tune": True}),
        ("bilstm_pooling/last_clip", ravdess, ("lstm",), {"pooling": "last"}),
        ("bilstm_pooling/last_noclip", ravdess, ("lstm",), {"pooling": "last", "grad_clip": 0}),
        ("bilstm_pooling/mean_max", ravdess, ("lstm",), {"pooling": "mean_max"}),
        ("bilstm_pooling/mean_noclip", ravdess, ("lstm",), {"grad_clip": 0}),
    ]
    expected = {}
    for variant, tasks, models, changes in controls:
        for dataset, target in tasks:
            seeds = (17, 42, 73) if dataset == "meld" else (17, 42, 73, 101, 202)
            for seed in seeds:
                baseline = driver.Experiment(dataset, target, models, seed, "xpu").config()
                expected[variant, dataset, target, seed] = dict(baseline, **changes)
    assert observed == expected
    assert len(observed) == 99
    assert sum(len(config["models"]) for config in observed.values()) == 177


def test_filtered_ablation_preview_recognizes_complete_matching_runs(benchmark_run, capsys):
    benchmark, source, _ = benchmark_run
    root = benchmark.parent
    destination = root / "ablations" / "unweighted" / source.relative_to(benchmark)
    shutil.copytree(source, destination)
    path = destination / "run.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["class_weighting"] = False
    path.write_text(json.dumps(config), encoding="utf-8")
    for model in config["models"]:
        (destination / f"{model}_predictions.csv").write_text("key,true,predicted\nc,neutral,neutral\n", encoding="utf-8")
        (destination / f"{model}_confusion.csv").write_text("true/predicted,neutral\nneutral,1\n", encoding="utf-8")
        (destination / f"{model}_classification.json").write_text('{"neutral": {"recall": 1}}', encoding="utf-8")
        if model != "svm":
            (destination / f"{model}_history.csv").write_text("epoch,train_loss,dev_macro_f1\n1,1,1\n",
                                                              encoding="utf-8")

    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    cli = ["--stage", "ablations", "--ablations", "unweighted", "--tasks", "meld",
           "--seeds", "42", "73", "--dry-run"]
    for extra, expected in (([], "[SKIP]"), (["--force"], "[FORCE]")):
        assert driver.main(cli + extra, results_root=root) == 0
        lines = [line for line in capsys.readouterr().out.splitlines() if " -> " in line]
        assert len(lines) == 2
        assert any(expected in line and str(destination) in line for line in lines)
        assert any("[RUN]" in line and "seed=73" in line for line in lines)
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    (destination / "cnn_predictions.csv").unlink()
    assert driver.main(cli, results_root=root) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if " -> " in line]
    assert len(lines) == 2 and all("[RUN]" in line for line in lines)
