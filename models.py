"""Traditional baselines and comparable sequence classifiers."""

import re
from collections import Counter

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader


MODELS = ("svm", "cnn", "lstm", "transformer")
TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")


def tokenize(text):
    return TOKEN.findall(text.lower())


def label_indices(subset, classes):
    return np.array([classes.index(sample.label) for sample in subset], dtype=np.int64)


def svm_predictions(splits, classes, text, weighted):
    classifier = LinearSVC(class_weight="balanced" if weighted else None, dual="auto", max_iter=5000)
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


def prepare_sequences(splits, classes, text):
    if text:
        counts = Counter(token for sample in splits["train"] for token in tokenize(sample.value))
        vocab = {token: index for index, (token, _) in enumerate(counts.most_common(19998), start=2)}
        input_size = len(vocab) + 2

        def encode(value):
            tokens = [vocab.get(token, 1) for token in tokenize(value)[:80]]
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


class SequenceClassifier(nn.Module):
    def __init__(self, model, text, input_size, n_classes):
        super().__init__()
        hidden = 64
        self.model = model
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
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, n_classes))

    def forward(self, values, lengths):
        x = self.project(values)
        steps = torch.arange(values.size(1), device=values.device)
        padding = steps.unsqueeze(0) >= lengths.to(values.device).unsqueeze(1)
        x = x.masked_fill(padding.unsqueeze(-1), 0)
        if self.model == "cnn":
            states = self.encoder(x.transpose(1, 2)).transpose(1, 2).relu()
        elif self.model == "lstm":
            packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            _, (states, _) = self.encoder(packed)
            return self.classifier(torch.cat((states[0], states[1]), dim=1))
        else:
            angles = steps[:, None] * self.position_rates
            position = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
            states = self.encoder(x + position, src_key_padding_mask=padding)
        pooled = states.masked_fill(padding.unsqueeze(-1), 0).sum(dim=1)
        pooled = pooled / lengths.to(values.device).unsqueeze(1)
        return self.classifier(pooled)


def predict(model, loader, device):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(values.to(device), lengths).argmax(dim=1).cpu().numpy()
                               for values, lengths, _ in loader])


def train_sequence(model_name, prepared, labels, classes, args, device):
    sequences, input_size = prepared
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        split: DataLoader(rows, batch_size=args.batch_size, shuffle=(split == "train"),
                          generator=generator if split == "train" else None, collate_fn=collate)
        for split, rows in sequences.items()
    }
    model = SequenceClassifier(model_name, args.dataset == "meld", input_size, len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    counts = np.bincount(labels["train"], minlength=len(classes))
    weights = np.ones(len(classes)) if args.unweighted else len(labels["train"]) / (len(classes) * counts)
    weighted = torch.as_tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weighted, reduction="sum")
    best_score = -1.0
    best_state = None
    history = []
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_weight = 0.0
        for values, lengths, targets in loaders["train"]:
            targets = targets.to(device)
            optimizer.zero_grad()
            logits = model(values.to(device), lengths)
            loss_sum = criterion(logits, targets)
            weight_sum = weighted[targets].sum()
            (loss_sum / weight_sum).backward()
            optimizer.step()
            total_loss += loss_sum.detach().item()
            total_weight += weight_sum.item()
        predictions = predict(model, loaders["dev"], device)
        score = f1_score(labels["dev"], predictions, labels=np.arange(len(classes)), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": total_loss / total_weight, "dev_macro_f1": score})
        print(f"  {model_name} epoch {epoch:02d}/{args.epochs}  dev Macro-F1 {score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    return predict(model, loaders["test"], device), history
