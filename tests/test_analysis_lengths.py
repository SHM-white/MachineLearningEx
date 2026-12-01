"""Source measurements include punctuation, full utterances and valid feature frames."""

import csv

import numpy as np
from scipy.io import wavfile

from analysis_lengths import measure_lengths
from data import MELD_FILES


def test_meld_lengths_follow_model_tokenizer_before_truncation(tmp_path):
    utterances = {"train": "can't " * 120 + "!", "dev": "", "test": "Hey!"}
    for filename, split in MELD_FILES.items():
        with (tmp_path / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("Utterance", "Dialogue_ID", "Utterance_ID", "Emotion"))
            writer.writerow((utterances[split], 0, 0, "neutral"))
    assert measure_lengths("meld", [tmp_path]) == {
        "train:0:0": 121, "dev:0:0": 0, "test:0:0": 2,
    }


def test_ravdess_length_counts_extracted_frames_after_audio_cap(tmp_path):
    key = "03-02-01-01-01-01-02.wav"
    wavfile.write(tmp_path / key, 8000, np.zeros(8000 * 6, dtype=np.int16))
    assert measure_lengths("ravdess-song", [tmp_path]) == {key: 249}
