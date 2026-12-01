"""Shared text processing and the linear SVM baseline."""

import random
import re
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import TypedDict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from data import Sample


MODELS = ("svm", "cnn", "lstm", "transformer")
TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")


def seed_everything(seed: int, torch_module: ModuleType | None = None) -> None:
    """Seed Python, NumPy and, when supplied, PyTorch and its available devices."""
    random.seed(seed)
    np.random.seed(seed)
    if torch_module is not None:
        torch_module.manual_seed(seed)
        for name in ("xpu", "cuda"):
            backend = getattr(torch_module, name, None)
            if backend is not None and backend.is_available():
                backend.manual_seed_all(seed)


def tokenize(text):
    return TOKEN.findall(text.lower())


def label_indices(subset, classes):
    return np.array([classes.index(sample.label) for sample in subset], dtype=np.int64)


class EpochMetrics(TypedDict):
    """Training loss and development score for a completed sequence-model epoch."""

    epoch: int
    train_loss: float
    dev_macro_f1: float


class SVMInfo(TypedDict):
    """Selected regularization and its development score when tuning was enabled."""

    svm_best_c: float
    svm_dev_macro_f1: float | None


def svm_predictions(
    splits: Mapping[str, Sequence[Sample]], classes: Sequence[str], text: bool,
    weighted: bool, seed: int, tune: bool = False,
) -> tuple[np.ndarray, list[EpochMetrics], SVMInfo]:
    """Fit on train, optionally select C on dev, and predict the held-out test set."""
    def features(subset: Sequence[Sample]):
        """Keep raw text for TF-IDF or pool numerical sequences for scaling."""
        if text:
            return [sample.value for sample in subset]
        return np.stack([np.concatenate((sample.value.mean(axis=0), sample.value.std(axis=0)))
                         for sample in subset])

    preprocessor = (TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2),
                                    sublinear_tf=True) if text else StandardScaler())
    train_x = preprocessor.fit_transform(features(splits["train"]))
    train_y = label_indices(splits["train"], classes)

    def fit(c: float) -> LinearSVC:
        """Fit one candidate on the shared training representation."""
        return LinearSVC(C=c, class_weight="balanced" if weighted else None, dual="auto",
                         max_iter=5000, random_state=seed).fit(train_x, train_y)

    best = fit(1.0)
    best_score = None
    if tune:
        dev_x = preprocessor.transform(features(splits["dev"]))
        dev_y = label_indices(splits["dev"], classes)

        def score(model: LinearSVC) -> float:
            """Score every class on the development split."""
            return float(f1_score(dev_y, model.predict(dev_x), labels=range(len(classes)),
                                  average="macro", zero_division=0))

        best_score = score(best)
        for c in (0.01, 0.1, 10.0):
            candidate = fit(c)
            candidate_score = score(candidate)
            if candidate_score > best_score:
                best, best_score = candidate, candidate_score

    predictions = best.predict(preprocessor.transform(features(splits["test"])))
    return predictions, [], {"svm_best_c": best.C, "svm_dev_macro_f1": best_score}
