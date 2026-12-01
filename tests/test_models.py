"""Exercise sequence encoders, training, SVM selection and command-line switches."""

import csv
import json
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.utils.rnn import pad_packed_sequence

from data import MELD_FILES, MELD_LABELS, Sample
from main import parse_args, run
from models import seed_everything, svm_predictions
from sequence_models import SequenceClassifier, train_sequence


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    """Avoid thread-pool overhead on the small CPU batches in this module."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("architecture", ["cnn", "lstm", "transformer"])
@pytest.mark.parametrize("pooling", ["mean", "last", "mean_max"])
@pytest.mark.parametrize("text", [False, True], ids=["numeric", "text"])
def test_sequence_forward_backward_and_padding(architecture, pooling, text):
    """Padding is invisible and the selected pooling reaches every trainable stage."""
    torch.manual_seed(19)
    model = SequenceClassifier(architecture, text, 8, 3, pooling=pooling).eval()
    lengths = torch.tensor([3, 5, 1])
    padding = torch.arange(7).unsqueeze(0) >= lengths.unsqueeze(1)
    values = torch.randint(1, 8, (3, 7)) if text else torch.randn(3, 7, 8)
    values[padding] = 0
    changed = values.clone()
    changed[padding] = 7 if text else 123.5

    # Capture the encoder output to compute the expected reduction one valid row at a time.
    outputs = []
    hook = model.encoder.register_forward_hook(lambda layer, inputs, output: outputs.append(output))
    logits = model(values, lengths)
    hook.remove()
    encoded = outputs[0]
    if architecture == "lstm":
        packed, (hidden, _) = encoded
        states, _ = pad_packed_sequence(packed, batch_first=True)
    elif architecture == "cnn":
        states = encoded.transpose(1, 2).relu()
    else:
        states = encoded

    if architecture == "lstm" and pooling == "last":
        expected = torch.cat((hidden[0], hidden[1]), dim=1)
    else:
        rows = [row[:length] for row, length in zip(states, lengths)]
        if pooling == "last":
            expected = torch.stack([row[-1] for row in rows])
        elif pooling == "mean":
            expected = torch.stack([row.mean(dim=0) for row in rows])
        else:
            expected = torch.stack([torch.cat((row.mean(dim=0), row.amax(dim=0))) for row in rows])
    assert logits.shape == (3, 3)
    torch.testing.assert_close(logits, model.classifier(expected), atol=1e-5, rtol=0)
    with torch.no_grad():
        torch.testing.assert_close(logits, model(changed, lengths), atol=1e-5, rtol=0)

    nn.functional.cross_entropy(logits, torch.tensor([0, 2, 1])).backward()
    for block in (model.project, model.encoder, model.classifier):
        gradients = [parameter.grad for parameter in block.parameters()]
        assert all(grad is not None and grad.isfinite().all() for grad in gradients)
        assert any(torch.count_nonzero(grad) > 0 for grad in gradients)


@pytest.fixture
def tiny_sequences():
    """Produce unequal-length EEG-like sequences with both labels in each split."""
    rng = torch.Generator().manual_seed(43)
    classes = ["low", "high"]
    sizes = {"train": 6, "dev": 4, "test": 4}
    labels = {split: np.arange(size) % 2 for split, size in sizes.items()}
    splits = {
        split: [(torch.randn(2 + i % 3, 4, generator=rng) + int(label), int(label))
                for i, label in enumerate(targets)]
        for split, targets in labels.items()
    }
    return (splits, 4), labels, classes


@pytest.mark.parametrize("limit", [0.0001, 0.0], ids=["enabled", "disabled"])
def test_training_gradient_norm_at_optimizer_step(tiny_sequences, monkeypatch, limit):
    """Inspect the actual gradient norm that reaches AdamW after backpropagation."""
    optimizer_step = torch.optim.AdamW.step
    observed = []

    def capture_step(optimizer, *args, **kwargs):
        gradients = [p.grad.detach().norm() for group in optimizer.param_groups
                     for p in group["params"] if p.grad is not None]
        observed.append(torch.stack(gradients).norm().item())
        return optimizer_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", capture_step)
    args = parse_args(["--dataset", "dreamer", "--epochs", "1", "--batch-size", "3",
                       "--grad-clip", str(limit), "--pooling", "mean_max"])
    predictions, history, params = train_sequence("lstm", *tiny_sequences, args, "cpu")
    assert len(history) == 1 and predictions.shape == (4,)
    reference = SequenceClassifier("lstm", False, 4, 2, pooling="mean_max")
    assert params == sum(p.numel() for p in reference.parameters() if p.requires_grad)
    assert len(observed) == 2 and min(observed) > 0
    if limit:
        assert max(observed) <= limit * 1.001
    else:
        assert min(observed) > 0.0001


def test_training_reproducible_after_rng_perturbation(tiny_sequences):
    """Two invocations with the same seed reproduce training loss and predictions."""
    args = parse_args(["--dataset", "dreamer", "--epochs", "2", "--batch-size", "3"])
    first = train_sequence("lstm", *tiny_sequences, args, "cpu")
    seed_everything(args.seed + 1, torch)
    second = train_sequence("lstm", *tiny_sequences, args, "cpu")
    np.testing.assert_array_equal(first[0], second[0])
    assert first[1:] == second[1:]


def test_seed_everything_seeds_each_cpu_rng():
    """Sampling from Python, NumPy and PyTorch repeats after reseeding."""
    def draw():
        return random.random(), np.random.random(), torch.rand(()).item()

    seed_everything(19, torch)
    first = draw()
    seed_everything(19, torch)
    assert draw() == first


def test_svm_uses_development_labels_for_c_selection():
    """The dev and test labels prefer different margins on the same feature values."""
    classes = ["low", "high"]

    def rows(values, labels):
        return [Sample(str(i), classes[label], np.array([[value]], dtype=np.float32))
                for i, (value, label) in enumerate(zip(values, labels, strict=True))]

    splits = {
        "train": rows(range(6), [0, 0, 0, 0, 1, 1]),
        "dev": rows([2.9, 3.3, 3.7], [0, 0, 1]),
        "test": rows([2.9, 3.3, 3.7], [0, 1, 1]),
    }
    tuned, _, info = svm_predictions(splits, classes, False, True, 19, tune=True)
    assert info["svm_best_c"] == 10.0
    assert info["svm_dev_macro_f1"] == 1.0
    np.testing.assert_array_equal(tuned, [0, 0, 1])

    fixed, _, fixed_info = svm_predictions(splits, classes, False, True, 19)
    assert fixed_info["svm_best_c"] == 1.0
    np.testing.assert_array_equal(fixed, [0, 1, 1])


def test_text_svm_preferred_c_on_tie():
    """Exercise TF-IDF and the deterministic tie-break on a separable document set."""
    classes = ["cold", "hot"]
    splits = {split: [Sample(f"{split}-{i}", label, f"{label} {label} day")
                      for i, label in enumerate(classes)]
              for split in ("train", "dev", "test")}
    predicted, _, info = svm_predictions(splits, classes, True, False, 42, tune=True)
    np.testing.assert_array_equal(predicted, [0, 1])
    assert info["svm_best_c"] == info["svm_dev_macro_f1"] == 1.0


def test_tuned_svm_exports_validation_score(tmp_path):
    """Check the run metadata and metrics row agree on the tuned development score."""
    for name in MELD_FILES:
        with (tmp_path / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("Dialogue_ID", "Utterance_ID", "Speaker", "Utterance", "Emotion"))
            writer.writerows((i, 0, "A", emotion, emotion) for i, emotion in enumerate(MELD_LABELS))
    out = tmp_path / "runs"
    run(parse_args(["--dataset", "meld", "--models", "svm", "--data", str(tmp_path),
                    "--svm-tune", "--output", str(out)]))
    run_file, = out.rglob("run.json")
    metadata = json.loads(run_file.read_text(encoding="utf-8"))
    with run_file.with_name("metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        row, = csv.DictReader(handle)
    assert metadata["svm_tune"] and metadata["model_params"] == {"svm": None}
    assert metadata["svm_info"] == {"svm_best_c": 1.0, "svm_dev_macro_f1": 1.0}
    assert row["best_epoch"] == ""
    assert float(row["best_dev_macro_f1"]) == metadata["svm_info"]["svm_dev_macro_f1"]


@pytest.mark.parametrize(("dataset", "arguments"), [
    ("meld", ["--target", "arousal"]),
    ("dreamer", ["--context-window", "1"]),
    ("meld", ["--context-window", "-1"]),
    ("meld", ["--context-text-only"]),
    ("meld", ["--text-max-len", "0"]),
    ("dreamer", ["--text-max-len", "80"]),
    ("ravdess", ["--eeg-baseline"]),
    ("dreamer", ["--grad-clip", "-0.01"]),
    ("dreamer", ["--grad-clip", "nan"]),
    ("dreamer", ["--grad-clip", "inf"]),
])
def test_invalid_cli_arguments(dataset, arguments, capsys):
    """Each unsupported ablation fails during argument parsing with its flag name."""
    with pytest.raises(SystemExit) as error:
        parse_args(["--dataset", dataset, *arguments])
    assert error.value.code == 2
    assert arguments[0] in capsys.readouterr().err.splitlines()[-1]


def test_cli_ablation_defaults():
    """Default settings preserve the SVM and preprocessing baselines."""
    args = parse_args(["--dataset", "meld"])
    assert (args.pooling, args.grad_clip) == ("mean", 1.0)
    assert (args.context_window, args.eeg_baseline, args.svm_tune) == (0, False, False)
    assert args.context_text_only is False
