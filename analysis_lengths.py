"""Measure lengths of the sequences used in the benchmark."""

from pathlib import Path

from data import load_dataset
from models import tokenize


def measure_lengths(dataset: str, sources: list[Path]) -> dict[str, int]:
    """Count uncapped utterance tokens, extracted audio frames, or stimulus EEG windows.

    Both EEG rating targets use identical recordings. Loading valence once suffices
    for their sequence lengths. Each sample key matches the benchmark splits.csv.
    """
    samples, _ = load_dataset(dataset, sources, "valence")
    if dataset == "meld":
        return {sample.key: len(tokenize(sample.value)) for sample in samples}
    return {sample.key: len(sample.value) for sample in samples}
