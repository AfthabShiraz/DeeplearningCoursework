"""Independent A/B candidates. No changes to the original coursework models."""

from collections import Counter
from dataclasses import dataclass, replace
import re
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from data import tokens
from models import TextCNN, BiLSTM


@dataclass(frozen=True)
class Config:
    model: str = "fusion"
    clean: bool = False
    min_freq: int = 1
    filters: int = 64
    pool: bool = False
    norm: bool = False
    project: bool = False
    deep: bool = False
    embed_drop: float = 0.0
    dropout: float = 0.2
    lr: float = 0.001
    adamw: bool = False
    scheduler: bool = False
    patience: int | None = 3
    epochs: int = 20
    alpha: float = 0.0
    smoothing: float = 0.0

    def __post_init__(self):
        if (
            self.model not in ("cnn", "image", "fusion", "recurrent")
            or not 1 <= self.epochs <= 20
            or self.min_freq < 1
            or self.patience is not None
            and self.patience < 1
        ):
            raise ValueError(self)


def experiments(task, base=Config()):
    if task not in "AB" or len(task) != 1:
        raise ValueError(task)
    changes = dict(
        M0={},
        M1=dict(clean=True),
        M2=dict(min_freq=2),
        V2=dict(min_freq=3),
        M3=dict(embed_drop=0.2),
        E1=dict(embed_drop=0.1),
        M4=dict(filters=128),
        M5=dict(pool=True),
        M6=dict(norm=True),
        M7=dict(project=True),
        M8=dict(deep=True),
        H1=dict(adamw=True),
        H2=dict(lr=0.0005),
        LR3=dict(lr=0.0003),
        H3=dict(dropout=0.5),
        D3=dict(dropout=0.3),
        I0=dict(model="image"),
        I1=dict(model="image", norm=True),
        I2=dict(model="image", deep=True),
        TXT=dict(model="cnn"),
    )
    if task == "A":
        changes.update(
            R0=dict(model="recurrent"), M9=dict(model="recurrent", pool=True)
        )
    else:
        changes.update(
            W05=dict(alpha=0.5),
            W075=dict(alpha=0.75),
            W1=dict(alpha=1.0),
            S05=dict(smoothing=0.05),
            S1=dict(smoothing=0.1),
        )
    out = {k: replace(base, **opts) for k, opts in changes.items()}
    out.update(
        T0=Config(), T1=Config(patience=None), T2=Config(patience=None, scheduler=True)
    )
    return out


def words(s, clean):
    if not clean:
        return tokens(s)
    s = re.sub(r"https?://\S+|www\.\S+", " <URL> ", s.lower())
    s = re.sub(r"(?<!\w)@\w+", " <USER> ", s)
    s = re.sub(r"([!?.,])\1+", r"\1", s)
    return re.findall(r"<USER>|<URL>|\w+|[^\w\s#]", s)


def text_data(df, c):
    rows = [words(s, c.clean) for s in df.text]
    counts = Counter(
        w for row, split in zip(rows, df.split) if split == "train" for w in row
    )
    vocab = {
        w: i + 2
        for i, w in enumerate(sorted(w for w in counts if counts[w] >= c.min_freq))
    }
    audit = dict(vocab=len(vocab), singletons=sum(v == 1 for v in counts.values()))
    for split in ["train", "dev"]:
        part = [r for r, s in zip(rows, df.split) if s == split]
        flat = Counter(w for r in part for w in r[:64])
        audit[split + "_oov"] = sum(n for w, n in flat.items() if w not in vocab) / max(
            1, flat.total()
        )
        audit[split + "_truncated"] = sum(len(r) > 64 for r in part) / max(1, len(part))
        audit[split + "_lengths"] = dict(Counter(map(len, part)))
    encoded = [([vocab.get(w, 1) for w in row[:64]] or [1]) for row in rows]
    return torch.tensor([r + [0] * (64 - len(r)) for r in encoded]), vocab, audit


def pooled(h, lengths, avg):
    mask = torch.arange(h.size(2), device=h.device)[None, :] >= lengths[:, None]
    valid = h.masked_fill(mask[:, None, :], -torch.inf)
    values = [valid.amax(2)]
    if avg:
        values.append(h.masked_fill(mask[:, None, :], 0).sum(2) / lengths[:, None])
    return torch.cat(values, 1)


class Encoder(nn.Module):
    def __init__(self, c, n):
        super().__init__()
        self.c = c
        self.embedding = nn.Embedding(n, 128, padding_idx=0)
        self.dropout = nn.Dropout(c.embed_drop)
        if c.model == "recurrent":
            self.rnn = nn.LSTM(128, 96, batch_first=True, bidirectional=True)
            width = 192
        else:
            self.filters = nn.ModuleList(
                nn.Conv1d(128, c.filters, k) for k in (3, 4, 5)
            )
            width = 3 * c.filters
        if c.pool:
            width *= 2
        self.reduce = nn.Linear(width, 192) if width != 192 else nn.Identity()

    def forward(self, x):
        h = self.dropout(self.embedding(x))
        lengths = x.ne(0).sum(1).clamp_min(1)
        if self.c.model == "recurrent":
            seq = pack_padded_sequence(
                h, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            output, (last, _) = self.rnn(seq)
            if not self.c.pool:
                return torch.cat((last[-2], last[-1]), 1)
            padded, _ = pad_packed_sequence(output, batch_first=True)
            return self.reduce(pooled(padded.transpose(1, 2), lengths, True))
        return self.reduce(
            torch.cat(
                [
                    pooled(
                        conv(h.transpose(1, 2)).relu(),
                        (lengths - conv.kernel_size[0] + 1).clamp_min(1),
                        self.c.pool,
                    )
                    for conv in self.filters
                ],
                1,
            )
        )


class Variant(nn.Module):
    def __init__(self, c, n, classes):
        super().__init__()
        self.c = c
        fusion = c.model in ("fusion", "recurrent")

        def transform(width):
            if fusion and c.project:
                return nn.Sequential(
                    nn.Linear(width, 128), nn.LayerNorm(128), nn.ReLU()
                )
            return nn.LayerNorm(width) if c.norm else nn.Identity()

        if c.model != "image":
            if not c.embed_drop and not c.pool and c.filters == 64:
                self.encoder = (BiLSTM if c.model == "recurrent" else TextCNN)(n)
            else:
                self.encoder = Encoder(c, n)
            self.text = transform(192)
        if c.model != "cnn":
            self.image = transform(512)
        width = {"cnn": 192, "image": 512}.get(c.model, 256 if c.project else 704)
        if c.deep:
            self.head = nn.Sequential(
                nn.Linear(width, 256),
                nn.LayerNorm(256),
                nn.ReLU(),
                nn.Dropout(0.3 if c.model == "image" else 0.4),
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, classes),
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(width, 128),
                nn.ReLU(),
                nn.Dropout(c.dropout),
                nn.Linear(128, classes),
            )

    def forward(self, x, v):
        if self.c.model == "image":
            return self.head(self.image(v))
        t = self.text(self.encoder(x))
        if self.c.model == "cnn":
            return self.head(t)
        return self.head(torch.cat([t, self.image(v)], 1))
