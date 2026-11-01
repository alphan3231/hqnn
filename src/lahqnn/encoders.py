"""Per-lead classical encoders. All take (B, 1, L) and return (B, d)."""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=7, s=2, drop=0.1):
        super().__init__()
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, k, stride=s, padding=p, bias=False),
            nn.BatchNorm1d(cout),
            nn.GELU(),
            nn.Dropout(drop),
        )

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    def __init__(self, d=128, in_len=1000, drop=0.1, in_ch=1):
        super().__init__()
        self.body = nn.Sequential(
            ConvBlock(in_ch, 32, 9, 2, drop),
            ConvBlock(32, 64, 7, 2, drop),
            ConvBlock(64, 128, 5, 2, drop),
            ConvBlock(128, d, 5, 2, drop),
            nn.AdaptiveAvgPool1d(1),
        )
        self.d = d

    def forward(self, x):
        return self.body(x).flatten(1)


class SEBlock(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(c, max(4, c // r)), nn.ReLU(), nn.Linear(max(4, c // r), c), nn.Sigmoid()
        )

    def forward(self, x):  # x: (B, C, T)
        w = x.mean(dim=-1)
        return x * self.fc(w).unsqueeze(-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, k=5, s=2, se=False, drop=0.1):
        super().__init__()
        p = k // 2
        self.conv1 = nn.Conv1d(cin, cout, k, stride=s, padding=p, bias=False)
        self.bn1 = nn.BatchNorm1d(cout)
        self.conv2 = nn.Conv1d(cout, cout, k, padding=p, bias=False)
        self.bn2 = nn.BatchNorm1d(cout)
        self.se = SEBlock(cout) if se else nn.Identity()
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.short = (
            nn.Sequential(nn.Conv1d(cin, cout, 1, stride=s, bias=False), nn.BatchNorm1d(cout))
            if (cin != cout or s != 1)
            else nn.Identity()
        )

    def forward(self, x):
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return self.act(h + self.short(x))


class ResNet1D(nn.Module):
    def __init__(self, d=128, se=False, blocks=(1, 1, 1, 1), drop=0.1, in_len=1000,
                 in_ch=1):
        super().__init__()
        chans = (32, 64, 128, d)
        self.stem = ConvBlock(in_ch, 32, 9, 2, drop)
        layers = []
        prev = 32
        for stage, (c, n) in enumerate(zip(chans, blocks)):
            for i in range(n):
                layers.append(ResBlock(prev, c, s=2 if i == 0 else 1, se=se, drop=drop))
                prev = c
        self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1))
        self.d = d

    def forward(self, x):
        return self.body(self.stem(x)).flatten(1)


class SEResNet1D(ResNet1D):
    def __init__(self, **kw):
        kw.setdefault("se", True)
        super().__init__(**kw)


class BiGRU(nn.Module):
    def __init__(self, d=128, hidden=96, drop=0.1, in_len=1000, in_ch=1):
        super().__init__()
        self.stem = nn.Sequential(ConvBlock(in_ch, 32, 9, 2, drop), ConvBlock(32, 64, 7, 2, drop))
        self.rnn = nn.GRU(64, hidden, batch_first=True, bidirectional=True, num_layers=2,
                          dropout=drop)
        self.proj = nn.Linear(2 * hidden, d)
        self.d = d

    def forward(self, x):
        h = self.stem(x).transpose(1, 2)
        out, _ = self.rnn(h)
        return self.proj(out.mean(1))


class Transformer1D(nn.Module):
    def __init__(self, d=128, depth=4, heads=4, patch=25, drop=0.1, in_len=1000,
                 in_ch=1):
        super().__init__()
        self.stem = ConvBlock(in_ch, d, patch, patch, drop)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth)
        self.pos = nn.Parameter(torch.zeros(1, in_len // patch + 1, d))
        self.norm = nn.LayerNorm(d)
        self.d = d

    def forward(self, x):
        h = self.stem(x).transpose(1, 2)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], 1)
        h = h + self.pos[:, : h.shape[1]]
        return self.norm(self.enc(h))[:, 0]


class LeadEncoder(nn.Module):
    """Share one per-lead encoder across the 12 leads -> (B, 12, d)."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.d = getattr(encoder, "d", None)
        if self.d is None:
            raise ValueError("encoder must expose .d")

    def forward(self, x):  # x: (B, 12, L)
        b, n, l = x.shape
        z = self.encoder(x.reshape(b * n, 1, l))
        return z.reshape(b, n, self.d)


ENCODERS = {
    "cnn": CNN1D,
    "resnet": ResNet1D,
    "seresnet": SEResNet1D,
    "gru": BiGRU,
    "transformer": Transformer1D,
}


def build_encoder(name: str, d: int = 128, **kw) -> LeadEncoder:
    """Per-lead shared encoder returning (B, 12, d)."""
    if name not in ENCODERS:
        raise KeyError(f"unknown encoder {name!r}; have {sorted(ENCODERS)}")
    return LeadEncoder(ENCODERS[name](d=d, in_ch=1, **kw))


def build_multilead(name: str, d: int = 128, **kw) -> nn.Module:
    """Single network over all 12 channels: the standard classical baseline."""
    if name not in ENCODERS:
        raise KeyError(f"unknown encoder {name!r}; have {sorted(ENCODERS)}")
    return ENCODERS[name](d=d, in_ch=12, **kw)
