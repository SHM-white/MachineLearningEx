"""Regression tests for group isolation, dialogue context and signal features."""

import csv
import pickle
from itertools import combinations

import numpy as np
import pytest
from scipy import io as spio
from scipy.io import wavfile

from data import (
    GROUPED_SPLITS, MELD_FILES, Sample, audio_features, eeg_features, load_dataset,
    load_meld, mel_filterbank, split_samples,
)
from sequence_models import prepare_sequences


def test_split_samples_is_exhaustive_disjoint_stratified_and_repeatable():
    classes = ("high", "low")
    samples = [Sample(f"s{group}:{trial}", classes[group % 2], "", f"s{group}")
               for group in range(12) for trial in range(2)]
    splits = split_samples(samples, classes, seed=19)
    assert splits == split_samples(samples, classes, seed=19)
    assert set(splits) == set(GROUPED_SPLITS)
    assert sorted(s.key for subset in splits.values() for s in subset) == sorted(s.key for s in samples)
    groups = []
    for subset in splits.values():
        assert {s.label for s in subset} == set(classes)
        groups.append({s.group for s in subset})
    assert all(left.isdisjoint(right) for left, right in combinations(groups, 2))


@pytest.mark.parametrize("n_groups", [0, 1, 2])
def test_split_samples_requires_three_groups(n_groups):
    samples = [Sample(str(i), "low", "", str(i)) for i in range(n_groups)]
    with pytest.raises(ValueError):
        split_samples(samples, ("low",), seed=19)


@pytest.mark.parametrize(("group", "split", "first"), [
    pytest.param("dev-group", "test", False, id="group-shared-by-dev-and-test"),
    pytest.param("other", "validation", False, id="unknown-split"),
    pytest.param("other", "", False, id="unassigned-last"),
    pytest.param("other", "", True, id="unassigned-first"),
])
def test_split_samples_rejects_invalid_presplit_records(group, split, first):
    """Every official split already covers all classes, so only the extra record is invalid."""
    samples = [Sample(name, "low", "", f"{name}-group", name) for name in GROUPED_SPLITS]
    extra = Sample("extra", "low", "", group, split)
    samples.insert(0 if first else len(samples), extra)
    with pytest.raises(ValueError):
        split_samples(samples, ("low",), seed=19)


@pytest.fixture
def meld_files(tmp_path):
    """Create shuffled turns and dialogue IDs shared across the official splits."""
    by_split = {
        "train": [
            (7, 10, "Alice", "current target"), (8, 2, "Bob", "other dialogue"),
            (7, 7, "Beth", "beyond window"), (7, 9, "Carol", "just before"),
            (7, 8, "Dave", "discardme " + "older " * 180),
        ],
        "dev": [(7, 1, "Eve", "only dev")],
        "test": [(7, 12, "Frank", "only test")],
    }
    files = {}
    for name, split in MELD_FILES.items():
        files[name] = tmp_path / name
        with files[name].open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("Dialogue_ID", "Utterance_ID", "Speaker", "Utterance", "Emotion"))
            writer.writerows((*row, "neutral") for row in by_split[split])
    return files


def test_meld_context_uses_only_preceding_numeric_turns_in_same_split_dialogue(meld_files):
    plain = {sample.key: sample for sample in load_meld(meld_files)}
    contextual = {sample.key: sample for sample in load_meld(meld_files, context_window=2)}
    assert contextual.keys() == plain.keys()
    assert plain["train:7:10"].value == "current target"
    assert plain["train:7:10"].speaker == "Alice"
    assert [key for key in contextual if key.startswith("train:7:")] == [
        "train:7:7", "train:7:8", "train:7:9", "train:7:10",
    ]
    older = plain["train:7:8"].value
    assert contextual["train:7:10"].value == (
        f"[CTX] Dave: {older} [SEP] [CTX] Carol: just before [SEP] [CUR] Alice: current target"
    )
    for key in ("train:8:2", "train:7:7", "dev:7:1", "test:7:12"):
        sample = plain[key]
        assert contextual[key].value == f"[CUR] {sample.speaker}: {sample.value}"


def test_meld_raw_context_only_prepends_same_dialogue_recent_turn_text(meld_files):
    plain = {sample.key: sample for sample in load_meld(meld_files)}
    raw = {sample.key: sample for sample in load_meld(meld_files, context_window=2, context_text_only=True)}
    assert raw.keys() == plain.keys()
    for key in ("train:8:2", "train:7:7", "dev:7:1", "test:7:12"):
        assert raw[key] == plain[key]
    for turn, turns_in_view in [(8, [7, 8]), (9, [7, 8, 9]), (10, [8, 9, 10])]:
        key = f"train:7:{turn}"
        assert raw[key].value == " ".join(plain[f"train:7:{prior}"].value for prior in turns_in_view)
        assert (raw[key].speaker, raw[key].group, raw[key].label) == (
            plain[key].speaker, plain[key].group, plain[key].label,
        )


@pytest.mark.parametrize("length_args,expected_length", [({}, 160), ({"text_max_len": 80}, 80)])
def test_prepare_sequences_drops_oldest_context_before_current_utterance(
    meld_files, length_args, expected_length,
):
    samples = load_meld(meld_files, context_window=2)
    splits = split_samples(samples, ("neutral",), seed=1)
    splits["dev"].append(Sample("probe", "neutral", "[CUR] Alice: current target"))
    splits["dev"].append(Sample("oldest", "neutral", "discardme"))
    prepared, _ = prepare_sequences(splits, ("neutral",), text=True, context_window=2, **length_args)
    sequences = {s.key: encoded.tolist() for s, (encoded, _) in zip(splits["train"], prepared["train"])}
    suffix, oldest = (encoded.tolist() for encoded, _ in prepared["dev"][-2:])
    encoded = sequences["train:7:10"]
    assert len(encoded) == expected_length
    assert min(suffix + oldest) > 1  # Probes use known tokens from the training vocabulary.
    assert encoded[-len(suffix):] == suffix
    assert oldest[0] not in encoded


def test_audio_short_stereo_matches_channel_average(tmp_path):
    rate = 16000
    filters = mel_filterbank(rate, 512)
    stereo = np.random.default_rng(21).normal(0, 0.1, (153, 2)).astype(np.float32)
    wavfile.write(tmp_path / "stereo.wav", rate, stereo)
    wavfile.write(tmp_path / "mono.wav", rate, stereo.mean(axis=1))
    features = audio_features(tmp_path / "stereo.wav", filters)
    assert features.shape == (1, 40)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    np.testing.assert_allclose(features, audio_features(tmp_path / "mono.wav", filters))


def test_audio_long_clip_uses_only_first_five_seconds(tmp_path):
    rate = 8000
    wave = np.random.default_rng(13).integers(-32000, 32001, size=rate * 6, dtype=np.int16)
    filters = mel_filterbank(16000, 512)
    wavfile.write(tmp_path / "full.wav", rate, wave)
    wavfile.write(tmp_path / "prefix.wav", rate, wave[:5 * rate])
    features = audio_features(tmp_path / "full.wav", filters)
    assert features.shape == (249, 40)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    np.testing.assert_array_equal(features, audio_features(tmp_path / "prefix.wav", filters))


@pytest.mark.parametrize(("n_channels", "n_samples", "shape"), [
    (32, 7680, (30, 128)), (32, 384, (1, 128)), (14, 7808, (30, 56)),
])
def test_eeg_feature_windows(n_channels, n_samples, shape):
    channels = np.random.default_rng(35).normal(size=(n_channels, n_samples)).astype(np.float32)
    features = eeg_features(channels)
    assert features.shape == shape
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_deap_loader_subtracts_each_trials_own_pre_stimulus_baseline(tmp_path):
    rng = np.random.default_rng(14)
    # A 128-sample periodic baseline makes the two allowed 2s slices equivalent.
    baselines = np.tile(rng.integers(-1000, 1000, size=(2, 32, 128), dtype=np.int16), (1, 1, 3))
    stimulus = rng.integers(-1000, 1000, size=(32, 7680), dtype=np.int16)
    waves = np.zeros((40, 40, 8064), dtype=np.int16)
    for trial in range(40):
        waves[trial, :32, :384] = baselines[trial % 2]
        waves[trial, :32, 384:] = stimulus
    path = tmp_path / "s01.dat"
    with path.open("wb") as stream:
        pickle.dump({"data": waves, "labels": np.ones((40, 4))}, stream, protocol=3)
    plain, _ = load_dataset("deap", [path], "valence")
    corrected, _ = load_dataset("deap", [path], "valence", eeg_baseline=True)
    expected = eeg_features(stimulus)
    for trial, base in enumerate(baselines):
        np.testing.assert_allclose(plain[trial].value, expected)
        np.testing.assert_allclose(corrected[trial].value, expected - eeg_features(base).mean(axis=0))
    assert not np.allclose(corrected[0].value, corrected[1].value)


def test_dreamer_loader_averages_only_the_matching_subject_and_trial_baseline(tmp_path):
    rng = np.random.default_rng(28)
    stimulus = rng.standard_normal((512, 14), dtype=np.float32)
    subjects = np.empty(2, dtype=object)
    expected = {}
    raw_features = eeg_features(stimulus.T)
    for person in range(2):
        baselines = np.empty(2, dtype=object)
        stimuli = np.empty(2, dtype=object)
        for trial in range(2):
            baseline = rng.standard_normal((3 * 256, 14), dtype=np.float32)
            stimuli[trial], baselines[trial] = stimulus, baseline
            key = f"s{person + 1:02}:{trial + 1:02}"
            expected[key] = raw_features - eeg_features(baseline.T).mean(axis=0)
        subjects[person] = {"EEG": {"baseline": baselines, "stimuli": stimuli}, "ScoreValence": [2, 4]}
    path = tmp_path / "DREAMER.mat"
    spio.savemat(path, {"DREAMER": {"Data": subjects}})
    plain, _ = load_dataset("dreamer", [path], "valence")
    corrected, _ = load_dataset("dreamer", [path], "valence", eeg_baseline=True)
    assert {sample.key for sample in corrected} == expected.keys()
    for sample in plain:
        np.testing.assert_allclose(sample.value, raw_features)
    for sample in corrected:
        np.testing.assert_allclose(sample.value, expected[sample.key])
