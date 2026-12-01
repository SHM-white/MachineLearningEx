"""Read supported emotion datasets and build independent sample splits."""

import csv
import io
import math
import pickle
import re
import shutil
import tarfile
import tempfile
import zipfile
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import io as spio
from scipy import signal


DATASETS = ("ravdess", "ravdess-song", "meld", "deap", "dreamer")
EEG_DATASETS = ("deap", "dreamer")
RAV_LABELS = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")
RAV_NAME = re.compile(r"03-01-(0[1-8])-0[12]-0[12]-0[12]-(\d{2})\.wav", re.I)
RAV_SONG_NAME = re.compile(r"03-02-(0[1-6])-0[12]-0[12]-0[12]-(\d{2})\.wav", re.I)
DEAP_NAME = re.compile(r"s(0[1-9]|[12]\d|3[0-2])\.dat", re.I)
MELD_FILES = {
    "train_sent_emo.csv": "train",
    "dev_sent_emo.csv": "dev",
    "test_sent_emo.csv": "test",
}
MELD_LABELS = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")
EEG_BANDS = ((4, 8), (8, 13), (13, 30), (30, 45))
GROUPED_SPLITS = ("train", "dev", "test")


@dataclass
class Sample:
    key: str
    label: str
    value: str | np.ndarray
    group: str = ""
    split: str = ""
    speaker: str = ""


def default_sources(dataset, root=Path("dataset")):
    folder = root / dataset
    # These two local downloads use generic archive names. Inspect their
    # member names before preferring them over a partial named download.
    if dataset in EEG_DATASETS:
        required = {"dreamer.mat"} if dataset == "dreamer" else {
            f"s{subject:02d}.dat" for subject in range(1, 33)
        }
        for archive in sorted(root.glob("archive*.zip")):
            try:
                with zipfile.ZipFile(archive) as package:
                    members = {Path(name).name.lower() for name in package.namelist()}
            except (OSError, zipfile.BadZipFile):
                continue
            if required <= members:
                return [archive]
    names = {
        "ravdess": ("ravdess", "audio_speech_actors", "actor_"),
        "ravdess-song": ("ravdess-song", "audio_song_actors", "actor_"),
        "meld": ("meld", *MELD_FILES),
        "deap": ("deap", "data_preprocessed_python"),
        "dreamer": ("dreamer",),
    }[dataset]
    sources = []
    if root.is_dir():
        sources = [item for item in sorted(root.iterdir()) if item.name.lower().startswith(names)]
    if not sources:
        raise ValueError(f"请把 {dataset} 数据放入 {folder}，或用 --data 指定路径。")
    return sources


def matches_dataset(name, dataset):
    if dataset in ("ravdess", "ravdess-song"):
        pattern = RAV_SONG_NAME if dataset == "ravdess-song" else RAV_NAME
        return pattern.fullmatch(name) is not None
    if dataset == "deap":
        return DEAP_NAME.fullmatch(name) is not None
    if dataset == "meld":
        return name.lower() in MELD_FILES
    return name.lower() == "dreamer.mat"


def is_archive(path):
    return path.name.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz"))


def extract_selected(path, dataset, destination):
    def copy_member(name, opener):
        basename = name.replace("\\", "/").rsplit("/", 1)[-1].lower()
        if matches_dataset(basename, dataset):
            target = destination / basename
            if target.exists():
                raise ValueError(f"{path} 中有重复数据文件 {basename}")
            with opener() as source, target.open("xb") as out:
                shutil.copyfileobj(source, out)

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                if not item.is_dir():
                    copy_member(item.filename, lambda: archive.open(item))
    else:
        with tarfile.open(path, "r|*") as archive:
            for item in archive:
                if item.isfile():
                    copy_member(item.name, lambda: archive.extractfile(item))


def collect_files(sources, dataset, temporary):
    selected = {}
    for source in sources:
        if not source.exists():
            raise ValueError(f"数据路径不存在：{source}")
        paths = sorted(path for path in source.rglob("*") if path.is_file()) if source.is_dir() else [source]
        for path in paths:
            if dataset == "meld" and path.name.lower() == "meld.raw.tar.gz":
                continue
            candidates = [path] if matches_dataset(path.name, dataset) else []
            if is_archive(path):
                destination = Path(tempfile.mkdtemp(dir=temporary))
                extract_selected(path, dataset, destination)
                candidates = sorted(destination.iterdir())
            for candidate in candidates:
                name = candidate.name.lower()
                if name in selected:
                    raise ValueError(f"发现重复数据文件 {name}，请只保留压缩包或解压目录中的一份。")
                selected[name] = candidate
    if not selected:
        raise ValueError(f"找不到 {dataset} 的输入文件，请核对 README 中的格式。")
    return selected


def load_meld(files, context_window=0):
    """Read official splits, optionally prefixing each turn with its dialogue history."""
    if context_window < 0:
        raise ValueError("context_window 必须非负。")
    if missing := MELD_FILES.keys() - files.keys():
        raise ValueError(f"MELD 缺少文件：{', '.join(sorted(missing))}")
    samples = []
    keys = set()
    for name, split in MELD_FILES.items():
        raw = files[name].read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        required = {"Utterance", "Emotion", "Dialogue_ID", "Utterance_ID"}
        if context_window:
            required.add("Speaker")
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{name} 缺少列：{', '.join(sorted(required - set(reader.fieldnames or [])))}")
        dialogues = defaultdict(list)
        for row in reader:
            utterance, label, dialogue, turn = ((row[column] or "").strip() for column in (
                "Utterance", "Emotion", "Dialogue_ID", "Utterance_ID",
            ))
            label = label.lower()
            key = f"{split}:{dialogue}:{turn}"
            if label not in MELD_LABELS or not dialogue or not turn or key in keys:
                raise ValueError(f"{name} 第 {reader.line_num} 行有无效标签、标识或重复记录。")
            keys.add(key)
            speaker = (row.get("Speaker") or "").strip()
            sample = Sample(key, label, utterance, f"{split}:{dialogue}", split, speaker)
            if context_window:
                dialogues[dialogue].append((int(turn), sample))
            else:
                samples.append(sample)
        for turns in dialogues.values():
            history = deque(maxlen=min(context_window, len(turns)))
            for _, sample in sorted(turns, key=lambda turn: turn[0]):
                message = f"{sample.speaker}: {sample.value}"
                sample.value = " [SEP] ".join((*history, f"[CUR] {message}"))
                samples.append(sample)
                history.append(f"[CTX] {message}")
    return samples


def mel_filterbank(rate, fft_size, bins=40):
    mel_max = 2595 * np.log10(1 + (rate / 2) / 700)
    edges = 700 * (10 ** (np.linspace(0, mel_max, bins + 2) / 2595) - 1)
    freq = np.fft.rfftfreq(fft_size, 1 / rate)
    lower = (freq - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None])
    upper = (edges[2:, None] - freq) / (edges[2:, None] - edges[1:-1, None])
    return np.maximum(0, np.minimum(lower, upper)).astype(np.float32)


def audio_features(path, filters):
    source_rate, wave = spio.wavfile.read(path)
    if np.issubdtype(wave.dtype, np.integer):
        limits = np.iinfo(wave.dtype)
        midpoint = (int(limits.max) + int(limits.min) + 1) / 2 if limits.min == 0 else 0
        wave = (wave.astype(np.float32) - midpoint) / max(abs(int(limits.min)), int(limits.max) - midpoint)
    else:
        wave = wave.astype(np.float32)
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if wave.size == 0 or not np.isfinite(wave).all():
        raise ValueError(f"音频为空或含非有限值：{path.name}")
    target_rate = 16000
    divisor = math.gcd(source_rate, target_rate)
    wave = signal.resample_poly(wave[: source_rate * 5], target_rate // divisor, source_rate // divisor)
    if len(wave) < 400:
        wave = np.pad(wave, (0, 400 - len(wave)))
    _, _, psd = signal.spectrogram(
        wave, fs=target_rate, window="hann", nperseg=400, noverlap=240, nfft=512,
        detrend=False,
    )
    log_mel = np.log(np.maximum(filters @ psd, 1e-10)).T
    # Average consecutive pairs of 10 ms frames to shorten the sequence.
    starts = np.arange(0, len(log_mel), 2)
    lengths = np.diff(np.r_[starts, len(log_mel)])[:, None]
    return (np.add.reduceat(log_mel, starts, axis=0) / lengths).astype(np.float32)


def load_ravdess(files, pattern=RAV_NAME):
    filters = mel_filterbank(16000, 512)
    samples = []
    for name, path in files.items():
        emotion, actor = pattern.fullmatch(name).groups()
        samples.append(Sample(name, RAV_LABELS[int(emotion) - 1], audio_features(path, filters), f"Actor_{actor}"))
    return samples


class DeapUnpickler(pickle.Unpickler):
    """Allow only the globals used by the original NumPy array format."""

    def find_class(self, module, name):
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return super().find_class(module, name)
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {"_reconstruct", "scalar"}:
            return super().find_class(module, name)
        if module == "_codecs" and name == "encode":
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"DEAP 文件中存在不支持的对象：{module}.{name}")


def eeg_features(channels):
    rate = 128
    width = 2 * rate
    if channels.ndim != 2 or channels.shape[1] < width:
        raise ValueError("EEG 试次需要二维通道数据且至少有两秒有效信号。")
    if not np.isfinite(channels).all():
        raise ValueError("EEG 试次含非有限值。")
    length = channels.shape[1] // width * width
    windows = channels[:, :length].reshape(channels.shape[0], -1, width).transpose(1, 0, 2)
    freq, psd = signal.welch(windows, fs=rate, nperseg=rate, noverlap=rate // 2, axis=-1)
    power = np.stack([psd[..., (freq >= low) & (freq < high)].sum(axis=-1)
                      for low, high in EEG_BANDS], axis=-1)
    relative = power / np.maximum(power.sum(axis=-1, keepdims=True), np.finfo(np.float32).tiny)
    return np.log(np.maximum(relative, 1e-8)).reshape(len(windows), -1).astype(np.float32)


def eeg_sample(subject, trial, score, threshold, channels, baseline_channels=None):
    """Build trial features, optionally subtracting its mean baseline log band powers."""
    if not math.isfinite(score):
        raise ValueError(f"{subject} 的第 {trial} 个试次缺少评分。")
    label = "high" if score > threshold else "low"
    features = eeg_features(channels)
    if baseline_channels is not None:
        features -= eeg_features(baseline_channels).mean(axis=0, keepdims=True)
    return Sample(f"{subject}:{trial:02}", label, features, subject)


def load_deap(files, target, eeg_baseline=False):
    samples = []
    for name, path in sorted(files.items()):
        with path.open("rb") as handle:
            record = DeapUnpickler(handle, encoding="latin1").load()
        data, labels = np.asarray(record["data"]), np.asarray(record["labels"])
        if data.shape != (40, 40, 8064) or labels.shape != (40, 4):
            raise ValueError(f"{name} 需要官方预处理 Python 数据，形状应为 (40, 40, 8064) 和 (40, 4)。")
        axis = ("valence", "arousal").index(target)
        for index, wave in enumerate(data):
            baseline = wave[:32, :384] if eeg_baseline else None
            samples.append(eeg_sample(path.stem.lower(), index + 1, float(labels[index, axis]),
                                      5, wave[:32, 384:], baseline))
    return samples


def _dreamer_channels(wave, subject, trial):
    """Convert one DREAMER stimulus or baseline recording to channel-first EEG."""
    wave = np.asarray(wave)
    if wave.ndim != 2 or wave.shape[1] != 14:
        raise ValueError(f"DREAMER {subject} 试次 {trial} 需要 14 列 EEG 通道。")
    return wave.T


def load_dreamer(files, target, eeg_baseline=False):
    record = spio.loadmat(files["dreamer.mat"], simplify_cells=True)["DREAMER"]
    samples = []
    for person, entry in enumerate(record["Data"], 1):
        subject = f"s{person:02}"
        scores = np.asarray(entry[f"Score{target.title()}"]).ravel()
        trials = entry["EEG"]["stimuli"]
        baselines = entry["EEG"]["baseline"] if eeg_baseline else None
        if len(trials) != len(scores):
            raise ValueError(f"DREAMER {subject} 的试次数和评分数不一致。")
        if eeg_baseline and len(baselines) != len(trials):
            raise ValueError(f"DREAMER {subject} 的试次数和基线数不一致。")
        for index, (wave, score) in enumerate(zip(trials, scores), 1):
            baseline = _dreamer_channels(baselines[index - 1], subject, index) if eeg_baseline else None
            samples.append(eeg_sample(subject, index, float(score), 3,
                                      _dreamer_channels(wave, subject, index), baseline))
    return samples


def load_dataset(dataset, sources, target, *, context_window=0, eeg_baseline=False):
    with tempfile.TemporaryDirectory(prefix="emotion-data-") as temporary:
        files = collect_files(sources, dataset, temporary)
        if dataset == "meld":
            return load_meld(files, context_window), MELD_LABELS
        if dataset == "ravdess":
            return load_ravdess(files), RAV_LABELS
        if dataset == "ravdess-song":
            return load_ravdess(files, RAV_SONG_NAME), RAV_LABELS[:6]
        loader = load_deap if dataset == "deap" else load_dreamer
        return loader(files, target, eeg_baseline), ("low", "high")


def split_samples(samples, classes, seed):
    required = set(classes)
    if any(sample.split for sample in samples):
        splits = {name: [] for name in GROUPED_SPLITS}
        assignment = {}
        for sample in samples:
            if sample.split not in splits:
                raise ValueError(f"{sample.key} 的预设划分无效：{sample.split!r}。")
            if assignment.setdefault(sample.group, sample.split) != sample.split:
                raise ValueError(f"分组 {sample.group!r} 出现在多个预设子集中。")
            splits[sample.split].append(sample)
    else:
        groups = sorted({sample.group for sample in samples})
        held_out = max(1, int(len(groups) * 0.15 + 0.5))
        if len(groups) - 2 * held_out < 1:
            raise ValueError("数据至少需要三个不同的演员或受试者，才能完成分组划分。")
        rng = np.random.default_rng(seed)
        group_labels = {group: set() for group in groups}
        for sample in samples:
            group_labels[sample.group].add(sample.label)
        for _ in range(256):
            order = rng.permutation(groups).tolist()
            subsets = (order[2 * held_out:], order[:held_out], order[held_out:2 * held_out])
            if all(set.union(*(group_labels[group] for group in subset)) == required for subset in subsets):
                break
        else:
            raise ValueError("无法为每个分组子集覆盖全部类别，请补齐数据后重试。")
        assignment = {group: name for name, subset in zip(GROUPED_SPLITS, subsets) for group in subset}
        splits = {name: [] for name in GROUPED_SPLITS}
        for sample in samples:
            splits[assignment[sample.group]].append(sample)
    for name, subset in splits.items():
        if missing := required - Counter(sample.label for sample in subset).keys():
            raise ValueError(f"{name} 缺少类别：{', '.join(sorted(missing))}。")
    return splits
