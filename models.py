"""Shared text processing and the linear SVM baseline."""

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


MODELS = ("svm", "cnn", "lstm", "transformer")
TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")


def tokenize(text):
    return TOKEN.findall(text.lower())


def label_indices(subset, classes):
    return np.array([classes.index(sample.label) for sample in subset], dtype=np.int64)


def svm_predictions(splits, classes, text, weighted, seed):
    classifier = LinearSVC(
        class_weight="balanced" if weighted else None, dual="auto", max_iter=5000, random_state=seed,
    )
    if text:
        model = make_pipeline(
            TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True),
            classifier,
        )

        def features(subset):
            return [sample.value for sample in subset]
    else:
        model = make_pipeline(StandardScaler(), classifier)

        def features(subset):
            return np.stack([np.concatenate((sample.value.mean(axis=0), sample.value.std(axis=0)))
                             for sample in subset])

    model.fit(features(splits["train"]), label_indices(splits["train"], classes))
    return model.predict(features(splits["test"])), []
