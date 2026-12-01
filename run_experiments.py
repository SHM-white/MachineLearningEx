"""Run or resume the benchmark, controlled ablations, and paired CPU/XPU timing."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from contextlib import contextmanager, nullcontext
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import main as pipeline
from data import EEG_DATASETS, default_sources
from models import MODELS
from summarize_results import (
    Group, PENDING_PREFIX, _group, _read_run, main as summarize_benchmark,
    summarize_results, write_summary,
)


PROJECT = Path(__file__).resolve().parent
SEEDS = (17, 42, 73, 101, 202)
TASKS = {
    "meld": ("meld", "utterance"),
    "ravdess": ("ravdess", "speech"),
    "ravdess-song": ("ravdess-song", "song"),
    **{f"{dataset}-{target}": (dataset, target)
       for dataset in EEG_DATASETS for target in ("valence", "arousal")},
}
TIMING_TASKS = ("meld", "deap-valence")
DEVICES = ("cpu", "xpu")
PILOT_SEED = 42
MELD_LIMIT_SECONDS = 120


@dataclass(frozen=True)
class Ablation:
    folder: str
    tasks: tuple[str, ...]
    models: tuple[str, ...]
    flags: tuple[str, ...]


RAVDESS_TASKS = ("ravdess", "ravdess-song")
ABLATIONS = (
    Ablation("unweighted", ("meld",), MODELS, ("--unweighted",)),
    # Mean + no clipping completes the mean/last by clipping on/off factorial.
    *(Ablation(f"bilstm_pooling/{name}", RAVDESS_TASKS, ("lstm",),
               ("--pooling", pooling, "--grad-clip", clip))
      for name, pooling, clip in (("last_noclip", "last", "0"), ("last_clip", "last", "1.0"),
                                  ("mean_noclip", "mean", "0"), ("mean_max", "mean_max", "1.0"))),
    Ablation("meld_context", ("meld",), MODELS, ("--context-window", "2", "--text-max-len", "80")),
    Ablation("eeg_baseline", tuple(t for t, (d, _) in TASKS.items() if d in EEG_DATASETS),
             MODELS, ("--eeg-baseline",)),
    Ablation("svm_tune", tuple(TASKS), ("svm",), ("--svm-tune",)),
)
ABLATION_FAMILIES = tuple(dict.fromkeys(a.folder.split("/")[0] for a in ABLATIONS))


@lru_cache(maxsize=None)
def sources_for(dataset: str) -> list[Path]:
    """Resolve normal dataset defaults and verify the contents of the named EEG ZIPs."""
    data = PROJECT / "dataset"
    if dataset not in EEG_DATASETS:
        return default_sources(dataset, data)
    archive = data / {"deap": "archive(1).zip", "dreamer": "archive.zip"}[dataset]
    expected = ({"dreamer.mat"} if dataset == "dreamer" else
                {f"s{subject:02d}.dat" for subject in range(1, 33)})
    with zipfile.ZipFile(archive) as package:
        members = {Path(name).name.lower() for name in package.namelist()}
    if not expected <= members:
        raise ValueError(f"{archive} is missing {sorted(expected - members)}")
    return [archive]


@dataclass(frozen=True)
class Experiment:
    """A job with explicit input sources and the same defaults as the training CLI."""

    dataset: str
    target: str
    models: tuple[str, ...]
    seed: int
    device: str
    flags: tuple[str, ...] = ("--pooling", "mean", "--grad-clip", "1.0")

    def arguments(self) -> list[str]:
        """Build main.py arguments for this exact experiment."""
        args = ["--dataset", self.dataset, "--seed", str(self.seed), "--device", self.device,
                "--models", *self.models, "--data", *map(str, sources_for(self.dataset)), *self.flags]
        if self.dataset in EEG_DATASETS:
            args.extend(("--target", self.target))
        return args

    def config(self) -> dict:
        """Return all comparable inputs plus the expected resolved devices."""
        args = pipeline.parse_args(self.arguments())
        config = pipeline.experiment_config(args, args.data)
        model_devices = {name: "cpu" if name == "svm" else self.device for name in self.models}
        return dict(config, device=self.device if set(self.models) != {"svm"} else "cpu",
                    model_devices=model_devices)


def _matching_runs(root: Path, experiment: Experiment):
    """Yield runs matching every input, including model set and hyperparameters."""
    expected = experiment.config()
    # Manifests from before the optional text cap omit this key.
    expected.setdefault("text_max_len", None)
    models = sorted(expected.pop("models"))
    parent = root / experiment.dataset / experiment.target
    for manifest in sorted(parent.glob("*/run.json")):
        try:
            record = json.loads(manifest.read_text(encoding="utf-8-sig"))
            if (sorted(record["models"]) == models and
                    all(record.get(key) == value for key, value in expected.items())):
                yield manifest.parent
        except (ValueError, OSError, KeyError, TypeError, AttributeError):
            continue


def _complete(directory: Path) -> bool:
    """Use the summary reader's completeness, split and finite-metric checks."""
    try:
        _read_run(directory)
        return True
    except (OSError, KeyError, ValueError, TypeError, csv.Error):
        return False


def find_completed(root: Path, experiment: Experiment) -> Path | None:
    """Find a complete matching observation, including runs made directly with main.py."""
    return next((path for path in _matching_runs(root, experiment) if _complete(path)), None)


def _initial_wall_seconds(directory: Path) -> float | None:
    """Return the first measured subprocess wall time, preserving the pilot budget on force."""
    try:
        record = json.loads((directory / "wall_time.json").read_text(encoding="utf-8-sig"))
        seconds = float(record.get("initial_wall_seconds", record["wall_seconds"]))
        return seconds if math.isfinite(seconds) and seconds > 0 else None
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return None


@contextmanager
def _stage_lock(root: Path):
    """Serialize writers to a stage. The OS releases the lock if the driver exits."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".driver.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Another driver owns {root}. Retry after it finishes.") from exc
        yield


def run_experiment(root: Path, experiment: Experiment, *, dry_run: bool, force: bool,
                   require_wall: bool = False) -> Path:
    """Stage a subprocess, validate all its outputs, then publish one observation per config."""
    completed = find_completed(root, experiment)
    parent = root / experiment.dataset / experiment.target
    config = experiment.config()
    config["models"] = sorted(config["models"])
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    canonical = parent / f"seed-{experiment.seed}-{digest}"
    destination = completed or next(_matching_runs(root, experiment), canonical)
    first = _initial_wall_seconds(destination)
    action = "RUN"
    if completed is not None:
        action = "FORCE" if force else "SKIP"
        if require_wall and first is None:
            action = "REMEASURE"
            print("[BUDGET] The completed MELD pilot has no valid wall time; measuring it again.")
    print(f"[{action}] {experiment.dataset}/{experiment.target} seed={experiment.seed} "
          f"device={experiment.device} models={','.join(experiment.models)} "
          f"{' '.join(experiment.flags)} -> {destination}", flush=True)
    if dry_run:
        return destination

    # A killed child leaves only this config's staging area. Also clear it after an
    # interrupted force-run when the previous completed observation is being reused.
    staging = parent / f"{PENDING_PREFIX}{digest}"
    if staging.exists():
        shutil.rmtree(staging)
    if action == "SKIP":
        return destination
    start = time.perf_counter()
    subprocess.run([sys.executable, "-u", str(PROJECT / "main.py"), *experiment.arguments(),
                    "--output", str(staging)], cwd=PROJECT, check=True)
    wall = time.perf_counter() - start
    new = find_completed(staging, experiment)
    if new is None:
        raise ValueError(f"Training exited without a complete matching observation under {staging}")
    pipeline.write_json(new / "wall_time.json", {"wall_seconds": wall, "initial_wall_seconds": first or wall})
    if destination.exists():
        # Retain the old completed run until training succeeds. Publish metrics last so an
        # interrupted replacement can never pass resume checks using a mixture of two runs.
        (destination / "metrics.csv").unlink(missing_ok=True)
        for artifact in new.iterdir():
            if artifact.name != "metrics.csv":
                artifact.replace(destination / artifact.name)
        (new / "metrics.csv").replace(destination / "metrics.csv")
    else:
        new.rename(destination)
    shutil.rmtree(staging)
    print(f"[DONE] {destination} wall={wall:.3f}s", flush=True)
    return destination


def benchmark(root: Path, tasks: list[str], args) -> None:
    """Measure MELD first and apply its wall-time rule to the default seed matrix."""
    def run(task, seed, *, require_wall=False):
        experiment = Experiment(*TASKS[task], MODELS, seed, "xpu")
        return run_experiment(root, experiment, dry_run=args.dry_run, force=args.force,
                              require_wall=require_wall)

    seeds = args.seeds or SEEDS
    meld_seeds = seeds
    pilot = "meld" in tasks and PILOT_SEED in seeds
    if pilot:
        directory = run("meld", PILOT_SEED, require_wall=args.seeds is None)
        seconds = _initial_wall_seconds(directory)
        if args.seeds is None:
            if seconds is None and not args.dry_run:
                raise ValueError(f"Failed to record the MELD pilot wall time in {directory}")
            if seconds is None:
                print("[BUDGET] MELD seeds 101 and 202 are conditional on pilot wall <= 120s.")
            else:
                meld_seeds = SEEDS[:3] if seconds > MELD_LIMIT_SECONDS else SEEDS
                print(f"[BUDGET] MELD seed 42 wall={seconds:.3f}s; MELD seeds={list(meld_seeds)}.")
    for task in tasks:
        for seed in (meld_seeds if task == "meld" else seeds):
            if not (pilot and task == "meld" and seed == PILOT_SEED):
                run(task, seed)
    if not args.dry_run and set(tasks) == set(TASKS) and args.seeds is None:
        status = summarize_benchmark([str(root), "--csv", str(root / "summary.csv"),
                                      "--json", str(root / "summary.json")])
        if status:
            raise ValueError("Benchmark summary failed")


def timing(root: Path, tasks: list[str], args) -> None:
    """Run matched neural jobs serially and summarize the full paired matrix."""
    models = tuple(model for model in MODELS if model != "svm")
    devices = args.devices or DEVICES
    pairs = []
    for task in tasks:
        completed = {}
        for device in devices:
            experiment = Experiment(*TASKS[task], models, PILOT_SEED, device)
            completed[device] = run_experiment(root / device, experiment,
                                               dry_run=args.dry_run, force=args.force)
        if set(completed) == set(DEVICES):
            pairs.append((completed["cpu"], completed["xpu"]))
    if not args.dry_run and len(pairs) == len(TIMING_TASKS):
        from timing_results import write_timing_summary
        write_timing_summary(root, pairs)


def ablation_matrix(tasks=TASKS, seeds=SEEDS, families=ABLATION_FAMILIES):
    """Yield (output subfolder, experiment) on the corresponding benchmark seeds."""
    for variant in ABLATIONS:
        if variant.folder.split("/")[0] not in families:
            continue
        for task in variant.tasks:
            if task not in tasks:
                continue
            for seed in SEEDS[:3] if task == "meld" else SEEDS:
                if seed in seeds:
                    yield variant.folder, Experiment(*TASKS[task], variant.models, seed, "xpu", variant.flags)


def ablations(root: Path, tasks: list[str], args) -> None:
    """Run paired configurations and export a summary only for a complete matrix."""
    jobs = list(ablation_matrix(tasks, args.seeds or SEEDS, args.ablations or ABLATION_FAMILIES))
    if not jobs:
        raise ValueError("No matched ablation for the selected tasks, seeds and families")
    for folder, experiment in jobs:
        run_experiment(root / folder, experiment, dry_run=args.dry_run, force=args.force)
    if args.dry_run or len(jobs) != len(list(ablation_matrix())):
        return

    expected = Counter()
    for _, experiment in jobs:
        config = experiment.config()
        expected.update(_group(config, model) for model in experiment.models)
    rows, skipped = summarize_results(root)
    actual = {Group(**{key: row[key] for key in Group._fields}): row["n"] for row in rows}
    if skipped or actual != expected:
        raise ValueError(f"Incomplete ablation matrix: {skipped=}, "
                         f"missing={expected - Counter(actual)}, extra={Counter(actual) - expected}")
    write_summary(rows, root / "summary.csv", root / "summary.json")
    print(f"Wrote {len(rows)} groups from {sum(expected.values())} observations. Skipped 0 run directories.")


def main(argv: list[str] | None = None, *, results_root: Path = PROJECT / "results") -> int:
    """Dispatch a stage with optional selections for running or resuming smaller batches."""
    stages = ("benchmark", "ablations", "timing")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=stages)
    parser.add_argument("--stage", choices=stages, dest="named_stage")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, help="limit the stage to these tasks")
    parser.add_argument("--seeds", type=int, nargs="+", help="set benchmark seeds or filter matched ablation seeds")
    parser.add_argument("--ablations", nargs="+", choices=ABLATION_FAMILIES, help="limit ablation families")
    parser.add_argument("--devices", nargs="+", choices=DEVICES, help="limit the timing stage to these devices")
    parser.add_argument("--dry-run", action="store_true", help="show runs and resume decisions without writing")
    parser.add_argument("--force", action="store_true", help="replace completed matching runs after training succeeds")
    args = parser.parse_args(argv)
    stage = args.named_stage or args.stage
    if stage is None or (args.stage and args.named_stage and args.stage != args.named_stage):
        parser.error("specify one stage: benchmark, timing, or ablations")
    if args.ablations and stage != "ablations":
        parser.error("--ablations applies only to the ablations stage")
    if args.seeds and (stage == "timing" or any(not 0 <= seed < 2**32 for seed in args.seeds)):
        parser.error("--seeds accepts unsigned 32-bit seeds; timing always uses seed 42")
    if args.seeds and stage == "ablations" and set(args.seeds) - set(SEEDS):
        parser.error(f"ablations use the matched benchmark seeds {SEEDS}")
    if args.devices and stage != "timing":
        parser.error("--devices applies only to timing")
    available = TIMING_TASKS if stage == "timing" else TASKS
    tasks = list(dict.fromkeys(args.tasks or available))
    if set(tasks) - set(available):
        parser.error(f"{stage} supports tasks {', '.join(available)}")
    if args.seeds:
        args.seeds = list(dict.fromkeys(args.seeds))
    if args.devices:
        args.devices = list(dict.fromkeys(args.devices))
    root = results_root / stage
    with (nullcontext() if args.dry_run else _stage_lock(root)):
        {"benchmark": benchmark, "timing": timing, "ablations": ablations}[stage](root, tasks, args)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        sys.exit(f"Experiment failed: {exc}")
