"""Run an emotion recognition experiment and export its evaluation."""

import argparse
import csv
import json
import math
import sys
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data import DATASETS, EEG_DATASETS, default_sources, load_dataset, split_samples
from models import MODELS, label_indices, prepare_sequences, svm_predictions, train_sequence

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def parse_args():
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
    parser.add_argument("--unweighted", action="store_true", help="关闭类别权重，用于消融实验")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU 线程数")
    parser.add_argument("--output", type=Path, default=Path("results"), help="结果根目录")
    args = parser.parse_args()
    if args.dataset in EEG_DATASETS:
        args.target = args.target or "valence"
    elif args.target:
        parser.error("--target 仅用于 DEAP 和 DREAMER")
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


def save_evaluation(folder, model, elapsed, classes, test_samples, true, predicted, history):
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
    if history:
        write_csv(folder / f"{model}_history.csv", ("epoch", "train_loss", "dev_macro_f1"),
                  ((row["epoch"], row["train_loss"], row["dev_macro_f1"]) for row in history))
    best = max(history, key=lambda row: row["dev_macro_f1"]) if history else {}
    print(f"{model.upper():11s} Accuracy={metrics[0]:.4f}  Macro-F1={metrics[1]:.4f}  Weighted-F1={metrics[2]:.4f}")
    return (model, *metrics, best.get("epoch"), best.get("dev_macro_f1"), elapsed)


def run(args):
    sources = args.data or default_sources(args.dataset)
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 无法使用 CUDA，请选择 --device cpu。")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    print(f"读取 {args.dataset.upper()} 数据", flush=True)
    samples, classes = load_dataset(args.dataset, sources, args.target)
    splits = split_samples(samples, classes, args.seed)
    labels = {name: label_indices(subset, classes) for name, subset in splits.items()}
    target = args.target or ("utterance" if args.dataset == "meld" else "speech")
    root = args.output / args.dataset / target
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"seed-{args.seed}-", dir=root))
    sizes = {name: len(subset) for name, subset in splits.items()}
    print(f"样本数 {sizes}，运行设备 {device}，结果目录 {folder.resolve()}", flush=True)
    write_json(folder / "run.json", {
        "dataset": args.dataset,
        "target": target,
        "classes": classes,
        "seed": args.seed,
        "models": args.models,
        "device": device,
        "threads": args.threads,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "patience": args.patience,
        "class_weighting": not args.unweighted,
        "sources": [str(path.resolve()) for path in sources],
        "sizes": sizes,
        "class_counts": {name: dict(Counter(sample.label for sample in subset)) for name, subset in splits.items()},
        "versions": {"python": sys.version.split()[0], **{
            name: version(name) for name in ("numpy", "scipy", "scikit-learn", "torch", "matplotlib")
        }},
    })
    write_csv(folder / "splits.csv", ("split", "sample", "group", "label"),
              ((name, sample.key, sample.group, sample.label)
               for name, subset in splits.items() for sample in subset))

    text = args.dataset == "meld"
    prepared = prepare_sequences(splits, classes, text) if any(model != "svm" for model in args.models) else None
    results = []
    for model in args.models:
        start = time.perf_counter()
        if model == "svm":
            predicted, history = svm_predictions(splits, classes, text, not args.unweighted)
        else:
            predicted, history = train_sequence(model, prepared, labels, classes, args, device)
        elapsed = time.perf_counter() - start
        results.append(save_evaluation(folder, model, elapsed, classes, splits["test"],
                                       labels["test"], predicted, history))
        write_csv(folder / "metrics.csv", ("model", "accuracy", "macro_f1", "weighted_f1",
                                           "best_epoch", "best_dev_macro_f1", "elapsed_seconds"), results)
    print("实验完成", flush=True)


if __name__ == "__main__":
    try:
        run(parse_args())
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(f"实验无法完成：{exc}")
