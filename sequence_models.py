"""Preprocess sequences and train the PyTorch emotion classifiers."""

from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader

from models import EpochMetrics, seed_everything, tokenize


def text_max_seq_len(context_window: int, text_max_len: int | None = None) -> int:
    """Return the MELD token limit for single turns or turns with dialogue context."""
    if text_max_len is not None:
        return text_max_len
    return 160 if context_window > 0 else 80


def prepare_sequences(splits, classes, text, context_window=0, text_max_len=None):
    """Encode splits using training statistics, discarding the oldest text when context is enabled."""
    if text:
        max_len = text_max_seq_len(context_window, text_max_len)
        token_slice = slice(-max_len, None) if context_window > 0 else slice(max_len)
        counts = Counter(token for sample in splits["train"] for token in tokenize(sample.value))
        vocab = {token: index for index, (token, _) in enumerate(counts.most_common(19998), start=2)}
        input_size = len(vocab) + 2

        def encode(value):
            tokens = [vocab.get(token, 1) for token in tokenize(value)[token_slice]]
            return torch.tensor(tokens or [1], dtype=torch.long)
    else:
        scaler = StandardScaler()
        for sample in splits["train"]:
            scaler.partial_fit(sample.value)
        input_size = scaler.n_features_in_

        def encode(value):
            return torch.from_numpy(scaler.transform(value).astype(np.float32, copy=False))

    sequences = {
        name: [(encode(sample.value), classes.index(sample.label)) for sample in subset]
        for name, subset in splits.items()
    }
    return sequences, input_size


def collate(batch):
    values, targets = zip(*batch)
    lengths = torch.tensor([len(value) for value in values], dtype=torch.long)
    return pad_sequence(values, batch_first=True), lengths, torch.tensor(targets, dtype=torch.long)


def _pool_states(
    states: torch.Tensor, padding: torch.Tensor, lengths: torch.Tensor, pooling: str
) -> torch.Tensor:
    """Reduce valid encoder timesteps to one vector per sample."""
    if pooling == "last":
        batch = torch.arange(states.size(0), device=states.device)
        return states[batch, lengths - 1]
    mask = padding.unsqueeze(-1)
    mean = states.masked_fill(mask, 0).sum(dim=1) / lengths.unsqueeze(1)
    if pooling == "mean_max":
        maximum = states.masked_fill(mask, -torch.inf).max(dim=1).values
        return torch.cat((mean, maximum), dim=1)
    return mean


class SequenceClassifier(nn.Module):
    """Encode text or numeric sequences and classify pooled valid timesteps."""

    def __init__(self, model: str, text: bool, input_size: int, n_classes: int, pooling: str = "mean"):
        super().__init__()
        if pooling not in ("mean", "last", "mean_max"):
            raise ValueError(f"Unknown pooling mode: {pooling}")
        hidden = 64
        self.model = model
        self.pooling = pooling
        self.project = nn.Embedding(input_size, hidden, padding_idx=0) if text else nn.Linear(input_size, hidden)
        if model == "cnn":
            self.encoder = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        elif model == "lstm":
            self.encoder = nn.LSTM(hidden, hidden // 2, batch_first=True, bidirectional=True)
        else:
            layer = nn.TransformerEncoderLayer(hidden, 4, hidden * 2, dropout=0.2, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            rates = 10000 ** (-torch.arange(0, hidden, 2, dtype=torch.float32) / hidden)
            self.register_buffer("position_rates", rates)
        pooled_size = hidden * 2 if pooling == "mean_max" else hidden
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(pooled_size, n_classes))

    def forward(self, values, lengths):
        # Packing requires CPU lengths; reject empty sequences before masked max or mean.
        lengths = lengths.cpu()
        if lengths.shape != (values.size(0),) or ((lengths < 1) | (lengths > values.size(1))).any():
            raise ValueError("Each sequence needs a length between 1 and the padded sequence width.")
        steps = torch.arange(values.size(1), device=values.device)
        device_lengths = lengths.to(values.device)
        padding = steps.unsqueeze(0) >= device_lengths.unsqueeze(1)
        # Ignore even out-of-vocabulary token IDs in padding before embedding lookup.
        if values.ndim == 2:
            values = values.masked_fill(padding, 0)
        x = self.project(values).masked_fill(padding.unsqueeze(-1), 0)
        if self.model == "cnn":
            states = self.encoder(x.transpose(1, 2)).transpose(1, 2).relu()
        elif self.model == "lstm":
            packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            packed_out, (final, _) = self.encoder(packed)
            if self.pooling == "last":
                return self.classifier(torch.cat((final[0], final[1]), dim=1))
            states, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=values.size(1))
        else:
            angles = steps[:, None] * self.position_rates
            position = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
            states = self.encoder(x + position, src_key_padding_mask=padding)
        return self.classifier(_pool_states(states, padding, device_lengths, self.pooling))


def predict(model, loader, device):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(values.to(device), lengths).argmax(dim=1).cpu().numpy()
                               for values, lengths, _ in loader])


def train_sequence(model_name, prepared, labels, classes, args, device) -> tuple[np.ndarray, list[EpochMetrics], int]:
    """Fit one seeded sequence model and return test predictions, history and trainable size."""
    sequences, input_size = prepared
    seed_everything(args.seed, torch)
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        split: DataLoader(rows, batch_size=args.batch_size, shuffle=(split == "train"),
                          generator=generator if split == "train" else None, collate_fn=collate)
        for split, rows in sequences.items()
    }
    model = SequenceClassifier(model_name, args.dataset == "meld", input_size, len(classes), args.pooling).to(device)
    model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    counts = np.bincount(labels["train"], minlength=len(classes))
    weights = np.ones(len(classes)) if args.unweighted else len(labels["train"]) / (len(classes) * counts)
    weighted = torch.as_tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weighted, reduction="sum")
    best_score = -1.0
    best_state = None
    history: list[EpochMetrics] = []
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        total_weight = torch.zeros((), device=device)
        for values, lengths, targets in loaders["train"]:
            targets = targets.to(device)
            optimizer.zero_grad()
            logits = model(values.to(device), lengths)
            loss_sum = criterion(logits, targets)
            weight_sum = weighted[targets].sum()
            (loss_sum / weight_sum).backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_loss += loss_sum.detach()
            total_weight += weight_sum
        predictions = predict(model, loaders["dev"], device)
        score = f1_score(labels["dev"], predictions, labels=np.arange(len(classes)), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": (total_loss / total_weight).item(), "dev_macro_f1": score})
        print(f"  {model_name} epoch {epoch:02d}/{args.epochs}  dev Macro-F1 {score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return predict(model, loaders["test"], device), history, model_params
