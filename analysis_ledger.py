"""Build the CSV ledger, with one row per model and source experiment."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


LEDGER_NAME = "课设实验汇总.csv"
LEGACY_DIRS = ("deap", "dreamer", "meld", "ravdess", "ravdess-song", "硬件验证")
FIELDS = (
    "实验分组", "实验配置", "数据集", "任务", "模型", "种子", "类别加权", "实际设备",
    "训练数", "验证数", "测试数", "准确率", "宏平均F1", "加权F1", "验证最优轮",
    "验证最优宏平均F1", "结果目录", "请求设备", "设备名称", "池化", "梯度裁剪",
    "上下文窗口", "EEG基线校正", "SVM调参", "SVM选定C", "最大轮数", "批大小",
    "学习率", "早停耐心", "线程数", "参数量", "耗时秒", "运行Torch版本", "数据源", "存档副本目录",
)


def _source_path(root, directory):
    """Keep repository-relative links usable when the project moves."""
    return directory.resolve().relative_to(root.parent).as_posix()


def _rows(root, group, variant, directory, run, metrics, aliases=()):
    directory = _source_path(root, directory)
    devices = run.get("model_devices", {})
    sizes = run["sizes"]
    for model in sorted(metrics):
        scores = metrics[model]
        device = devices.get(model, "cpu" if model == "svm" else run["device"])
        yield {
            "实验分组": group, "实验配置": variant, "数据集": run["dataset"], "任务": run["target"],
            "模型": model, "种子": run["seed"], "类别加权": run["class_weighting"], "实际设备": device,
            "训练数": sizes["train"], "验证数": sizes["dev"], "测试数": sizes["test"],
            "准确率": scores["accuracy"], "宏平均F1": scores["macro_f1"], "加权F1": scores["weighted_f1"],
            "验证最优轮": scores.get("best_epoch"), "验证最优宏平均F1": scores.get("best_dev_macro_f1"),
            "结果目录": directory, "请求设备": run.get("requested_device"),
            "设备名称": run.get("device_name") if device == run["device"] else None,
            "池化": run.get("pooling"), "梯度裁剪": run.get("grad_clip"),
            "上下文窗口": run.get("context_window"), "EEG基线校正": run.get("eeg_baseline"),
            "SVM调参": run.get("svm_tune"), "SVM选定C": (run.get("svm_info") or {}).get("svm_best_c")
            if model == "svm" else None,
            "最大轮数": run.get("epochs"), "批大小": run.get("batch_size"), "学习率": run.get("learning_rate"),
            "早停耐心": run.get("patience"), "线程数": run.get("threads"),
            "参数量": run.get("model_params", {}).get(model), "耗时秒": scores.get("elapsed_seconds"),
            "运行Torch版本": run.get("versions", {}).get("torch"),
            "数据源": " | ".join(run.get("sources", [])), "存档副本目录": " | ".join(aliases),
        }


def _legacy_rows(root):
    # Archived copies of MELD and RAVDESS-Song runs have distinct paths. Prefer
    # the historical ledger's original link when the three source files match.
    previously_listed = set()
    if (root / LEDGER_NAME).exists():
        with (root / LEDGER_NAME).open(encoding="utf-8-sig", newline="") as stream:
            previously_listed = {r["结果目录"] for r in csv.DictReader(stream)
                                 if r.get("实验分组", "legacy") == "legacy"}
    copies = defaultdict(list)
    for name in LEGACY_DIRS:
        for manifest in sorted((root / name).rglob("run.json")):
            directory = manifest.parent
            fingerprint = tuple(hashlib.sha256((directory / filename).read_bytes()).digest()
                                for filename in ("run.json", "metrics.csv", "splits.csv"))
            copies[fingerprint].append(directory)
    for directories in copies.values():
        directories.sort(key=lambda path: (_source_path(root, path) not in previously_listed, path))
        directory, *aliases = directories
        run = json.loads((directory / "run.json").read_text(encoding="utf-8-sig"))
        with (directory / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            observations = list(csv.DictReader(stream))
        metrics = {row["model"]: row for row in observations}
        # Some historical runs stopped after saving a subset of the requested
        # models. The original ledger retained each finished model's scores.
        if len(metrics) != len(observations) or set(metrics) - set(run["models"]):
            raise ValueError(f"Unexpected or duplicate legacy metric rows in {directory}")
        variant = "hardware_check" if directory.relative_to(root).parts[0] == "硬件验证" else "historical"
        yield from _rows(root, "legacy", variant, directory, run, metrics,
                         [_source_path(root, path) for path in aliases])


def build_ledger(results_root: Path, index: dict, timing_index: dict) -> tuple[tuple, list]:
    """Read historical artifacts and append each model in the validated Round 2/3 indexes."""
    root = Path(results_root).resolve()
    rows = list(_legacy_rows(root))
    for groups, timed in ((index, False), (timing_index, True)):
        for variant, by_task in groups.items():
            group = "timing" if timed else "benchmark" if variant == "benchmark" else "ablations"
            for by_seed in by_task.values():
                for directory, run, metrics in by_seed.values():
                    rows.extend(_rows(root, group, variant, directory, run, metrics))
    order = {"benchmark": 0, "ablations": 1, "timing": 2, "legacy": 3}
    rows.sort(key=lambda r: (order[r["实验分组"]], r["实验配置"], r["数据集"], r["任务"], r["模型"],
                             int(r["种子"]), r["结果目录"]))
    if len(rows) != len({(r["结果目录"], r["模型"]) for r in rows}):
        raise ValueError("Duplicate source directory and model in the experiment ledger")
    return FIELDS, rows
