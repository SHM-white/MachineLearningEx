"""Run an emotion recognition experiment and export its evaluation."""

import argparse
import csv
import json
import math
import platform
import sys
import tarfile
import time
import uuid
import zipfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data import DATASETS, EEG_DATASETS, Sample, default_sources, load_dataset, split_samples
from models import MODELS, EpochMetrics, label_indices, seed_everything, svm_predictions

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate the options for one experiment."""
    parser = argparse.ArgumentParser(description="运行 RAVDESS、MELD、DEAP 或 DREAMER 的情绪识别实验")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", type=Path, nargs="+", help="一个或多个目录、压缩包或数据文件")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--target", choices=("valence", "arousal"), help="EEG 预测目标，默认 valence")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--pooling", choices=("mean", "last", "mean_max"), default="mean",
                        help="序列模型的时间池化方式，LSTM 的 last 使用双向最终隐状态")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="梯度范数上限，0 表示关闭")
    parser.add_argument("--context-window", type=int, default=0, help="MELD 同一对话中使用的历史话轮数")
    parser.add_argument("--text-max-len", type=int,
                        help="MELD 神经模型的输入 token 上限（默认单话轮 80，上下文模式 160）")
    parser.add_argument("--eeg-baseline", action="store_true", help="减去本试次刺激前 EEG 的平均对数相对频带功率")
    parser.add_argument("--svm-tune", action="store_true", help="按验证集 Macro-F1 选择 SVM 的 C")
    parser.add_argument("--unweighted", action="store_true", help="关闭类别权重，用于消融实验")
    parser.add_argument("--device", choices=("auto", "cuda", "xpu", "cpu"), default="auto",
                        help="神经网络训练设备，auto 依次检测 NVIDIA CUDA、Intel XPU、CPU；SVM 使用 CPU")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU 线程数")
    parser.add_argument("--output", type=Path, default=Path("results"), help="结果根目录")
    args = parser.parse_args(argv)
    if args.dataset in EEG_DATASETS:
        args.target = args.target or "valence"
    elif args.target:
        parser.error("--target 仅用于 DEAP 和 DREAMER")
    if args.eeg_baseline and args.dataset not in EEG_DATASETS:
        parser.error("--eeg-baseline 仅用于 DEAP 和 DREAMER")
    if args.context_window < 0 or (args.context_window > 0 and args.dataset != "meld"):
        parser.error("--context-window 必须非负，且仅 MELD 支持对话上下文")
    if args.text_max_len is not None and (args.dataset != "meld" or args.text_max_len < 1):
        parser.error("--text-max-len 仅用于 MELD，且必须大于 0")
    if not math.isfinite(args.grad_clip) or args.grad_clip < 0:
        parser.error("--grad-clip 必须为有限非负数")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed 必须介于 0 和 4294967295")
    if min(args.epochs, args.batch_size, args.patience, args.threads) < 1:
        parser.error("轮数、批量大小、早停轮数和线程数必须大于 0")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("学习率必须为有限正数")
    args.models = list(dict.fromkeys(args.models))
    return args


def write_csv(path, headings, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headings)
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def experiment_config(args, sources):
    """Return the reproducible inputs shared by run metadata and batch resume checks."""
    target = args.target or {"meld": "utterance", "ravdess": "speech", "ravdess-song": "song"}[args.dataset]
    return {
        "dataset": args.dataset, "target": target, "models": args.models, "seed": args.seed,
        "requested_device": args.device, "threads": args.threads, "epochs": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate, "patience": args.patience,
        "class_weighting": not args.unweighted, "pooling": args.pooling, "grad_clip": args.grad_clip,
        "context_window": args.context_window, "eeg_baseline": args.eeg_baseline, "svm_tune": args.svm_tune,
        **({"text_max_len": args.text_max_len} if args.text_max_len is not None else {}),
        "sources": [str(path.resolve()) for path in sources],
    }


def select_device(torch, requested):
    candidates = ("cuda", "xpu") if requested == "auto" else (requested,)
    for name in candidates:
        if name == "cpu":
            break
        backend = getattr(torch, name, None)
        if backend is not None and backend.is_available():
            return name, backend.get_device_name(backend.current_device())
    if requested not in ("auto", "cpu"):
        raise ValueError(f"无法使用 {requested.upper()}。请检查显卡驱动和对应后端的 PyTorch 安装，"
                         "或使用 --device auto 自动选择可用设备。")
    return "cpu", platform.processor() or platform.machine()


def save_evaluation(
    folder: Path, model: str, elapsed: float, classes: tuple[str, ...],
    test_samples: list[Sample], true: np.ndarray, predicted: np.ndarray,
    history: list[EpochMetrics], best_dev_macro_f1: float | None = None,
) -> tuple[str, float, float, float, int | None, float | None, float]:
    """Write per-model test artifacts and return a row for metrics.csv."""
    label_ids = np.arange(len(classes))
    metrics = (
        accuracy_score(true, predicted),
        f1_score(true, predicted, labels=label_ids, average="macro", zero_division=0),
        f1_score(true, predicted, labels=label_ids, average="weighted", zero_division=0),
    )
    report = classification_report(true, predicted, labels=label_ids, target_names=classes,
                                   output_dict=True, zero_division=0)
    write_json(folder / f"{model}_classification.json", report)
    write_csv(folder / f"{model}_predictions.csv", ("sample", "true", "predicted"),
              ((sample.key, classes[target], classes[pred])
               for sample, target, pred in zip(test_samples, true, predicted)))
    matrix = confusion_matrix(true, predicted, labels=label_ids)
    write_csv(folder / f"{model}_confusion.csv", ("true/predicted", *classes),
              ((label, *row) for label, row in zip(classes, matrix)))
    fig, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, label="Count")
    ax.set(title=f"{model.upper()} confusion matrix", xlabel="Predicted", ylabel="True")
    ax.set_xticks(label_ids, classes, rotation=35, ha="right")
    ax.set_yticks(label_ids, classes)
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            ax.text(j, i, str(count), ha="center", va="center",
                    color="white" if count > matrix.max() / 2 else "black")
    fig.savefig(folder / f"{model}_confusion.png", dpi=180)
    plt.close(fig)
    best_epoch = None
    if history:
        write_csv(folder / f"{model}_history.csv", ("epoch", "train_loss", "dev_macro_f1"),
                  ((row["epoch"], row["train_loss"], row["dev_macro_f1"]) for row in history))
        best = max(history, key=lambda row: row["dev_macro_f1"])
        best_epoch, best_dev_macro_f1 = best["epoch"], best["dev_macro_f1"]
    print(f"{model.upper():11s} Accuracy={metrics[0]:.4f}  Macro-F1={metrics[1]:.4f}  Weighted-F1={metrics[2]:.4f}")
    return (model, *metrics, best_epoch, best_dev_macro_f1, elapsed)


def run(args):
    sources = args.data or default_sources(args.dataset)
    has_sequence_models = any(model != "svm" for model in args.models)
    device = "cpu"
    device_name = platform.processor() or platform.machine()
    libraries = ["numpy", "scipy", "scikit-learn", "matplotlib"]
    try:
        import torch
    except ImportError as exc:
        if has_sequence_models:
            raise ValueError("CNN、LSTM 和 Transformer 需要 PyTorch，请安装 requirements.txt。") from exc
        torch = None
    seed_everything(args.seed, torch)
    if has_sequence_models:
        from sequence_models import prepare_sequences, text_max_seq_len, train_sequence

        torch.set_num_threads(args.threads)
        device, device_name = select_device(torch, args.device)
        libraries.append("torch")
    print(f"读取 {args.dataset.upper()} 数据", flush=True)
    samples, classes = load_dataset(args.dataset, sources, args.target,
                                    context_window=args.context_window, eeg_baseline=args.eeg_baseline)
    splits = split_samples(samples, classes, args.seed)
    labels = {name: label_indices(subset, classes) for name, subset in splits.items()}
    config = experiment_config(args, sources)
    root = args.output / args.dataset / config["target"]
    root.mkdir(parents=True, exist_ok=True)
    folder = root / f"seed-{args.seed}-{uuid.uuid4().hex[:12]}"
    folder.mkdir()
    sizes = {name: len(subset) for name, subset in splits.items()}
    print(f"样本数 {sizes}，运行设备 {device}（{device_name}），结果目录 {folder.resolve()}", flush=True)
    text = args.dataset == "meld"
    max_seq_len = None
    if has_sequence_models:
        max_seq_len = (text_max_seq_len(args.context_window, args.text_max_len) if text
                       else max(len(s.value) for s in samples))
    run_info = {
        **config,
        "classes": classes,
        "device": device,
        "device_name": device_name,
        "model_devices": {model: "cpu" if model == "svm" else device for model in args.models},
        "max_seq_len": max_seq_len,
        "model_params": {},
        "svm_info": None,
        "sizes": sizes,
        "class_counts": {name: dict(Counter(sample.label for sample in subset)) for name, subset in splits.items()},
        "versions": {"python": sys.version.split()[0], **{name: version(name) for name in libraries}},
    }
    write_json(folder / "run.json", run_info)
    write_csv(folder / "splits.csv", ("split", "sample", "group", "label"),
              ((name, sample.key, sample.group, sample.label)
               for name, subset in splits.items() for sample in subset))

    prepared = (prepare_sequences(splits, classes, text, args.context_window, args.text_max_len)
                if has_sequence_models else None)
    results = []
    for model in args.models:
        start = time.perf_counter()
        best_dev_macro_f1 = None
        if model == "svm":
            predicted, history, info = svm_predictions(splits, classes, text, not args.unweighted, args.seed,
                                                       tune=args.svm_tune)
            run_info["svm_info"] = info
            best_dev_macro_f1 = info["svm_dev_macro_f1"]
            params = None
        else:
            predicted, history, params = train_sequence(model, prepared, labels, classes, args, device)
        elapsed = time.perf_counter() - start
        results.append(save_evaluation(folder, model, elapsed, classes, splits["test"],
                                       labels["test"], predicted, history, best_dev_macro_f1))
        run_info["model_params"][model] = params
        write_json(folder / "run.json", run_info)
        write_csv(folder / "metrics.csv", ("model", "accuracy", "macro_f1", "weighted_f1",
                                           "best_epoch", "best_dev_macro_f1", "elapsed_seconds"), results)
    print("实验完成", flush=True)


if __name__ == "__main__":
    try:
        run(parse_args())
    except (ValueError, OSError, KeyError, zipfile.BadZipFile, tarfile.TarError) as exc:
        sys.exit(f"实验无法完成：{exc}")
