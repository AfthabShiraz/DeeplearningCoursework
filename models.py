import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class TextCNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embedding = nn.Embedding(n, 128, padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv1d(128, 64, k) for k in (3, 4, 5))

    def forward(self, x):
        h = self.embedding(x).transpose(1, 2)
        pooled = []
        for conv in self.filters:
            z = conv(h).relu()
            windows = (x.ne(0).sum(1) - conv.kernel_size[0] + 1).clamp(min=1)
            mask = torch.arange(z.size(2), device=x.device)[None, :] >= windows[:, None]
            pooled.append(z.masked_fill(mask[:, None, :], 0).amax(2))
        return torch.cat(pooled, 1)


class BiLSTM(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embedding = nn.Embedding(n, 128, padding_idx=0)
        self.rnn = nn.LSTM(128, 96, batch_first=True, bidirectional=True)

    def forward(self, x):
        packed = pack_padded_sequence(
            self.embedding(x),
            x.ne(0).sum(1).cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (h, _) = self.rnn(packed)
        return torch.cat((h[-2], h[-1]), 1)


class Model(nn.Module):
    def __init__(self, name, n, classes):
        super().__init__()
        self.name = name
        self.flags = name in ("flags", "drop", "no_flags")
        if name != "image":
            self.encoder = (BiLSTM if name in ("lstm", "recurrent") else TextCNN)(n)
        width = {"cnn": 192, "lstm": 192, "image": 512}.get(
            name, 704 + 2 * int(self.flags)
        )
        self.head = nn.Sequential(
            nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, classes)
        )

    def forward(self, x, v, available=None):
        if self.name == "image":
            return self.head(v)
        t = self.encoder(x)
        if self.name in ("cnn", "lstm"):
            return self.head(t)
        if available is None:
            available = v.new_ones(len(x), 2)
            if self.training and self.name in ("drop", "no_flags"):
                u = torch.rand(len(x), device=v.device)
                available[u < 0.15, 0] = 0
                available[(u >= 0.15) & (u < 0.30), 1] = 0
        parts = [t * available[:, :1], v * available[:, 1:]]
        if self.flags:
            parts.append(
                torch.zeros_like(available) if self.name == "no_flags" else available
            )
        return self.head(torch.cat(parts, 1))
