"""Lead graph: attention over the 12 ECG leads as nodes."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import LEAD_EDGES, LEADS


def adjacency(kind: str = "anatomical") -> np.ndarray:
    n = len(LEADS)
    idx = {name: i for i, name in enumerate(LEADS)}
    a = np.eye(n, dtype=np.float32)
    if kind == "none":
        return a
    if kind == "full":
        return np.ones((n, n), np.float32)
    for u, v in LEAD_EDGES:
        a[idx[u], idx[v]] = 1.0
        a[idx[v], idx[u]] = 1.0
    return a


class GATLayer(nn.Module):
    def __init__(self, d_in, d_out, heads=4, drop=0.1):
        super().__init__()
        self.h, self.dh = heads, d_out
        self.proj = nn.Linear(d_in, heads * d_out, bias=False)
        self.att = nn.Linear(2 * d_out, 1, bias=False)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(heads * d_out, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, mask):  # x (B,N,d) mask (N,N) 1=allowed
        b, n, _ = x.shape
        h = self.proj(x).view(b, n, self.h, self.dh).permute(0, 2, 1, 3)  # B,H,N,dh
        hi = h.unsqueeze(3).expand(b, self.h, n, n, self.dh)
        hj = h.unsqueeze(2).expand(b, self.h, n, n, self.dh)
        e = self.att(torch.cat([hi, hj], -1)).squeeze(-1)  # B,H,N,N
        e = e.masked_fill(mask.view(1, 1, n, n) == 0, float("-inf"))
        w = self.drop(torch.softmax(e, dim=-1))
        agg = torch.einsum("bhij,bhjd->bhid", w, h).reshape(b, n, self.h * self.dh)
        return self.norm(self.out(agg) + x)


class LeadGraphEncoder(nn.Module):
    def __init__(self, d=128, layers=2, heads=4, topo="anatomical", drop=0.1):
        super().__init__()
        self.layers = nn.ModuleList([GATLayer(d, d, heads, drop) for _ in range(layers)])
        mask = torch.tensor(adjacency(topo), dtype=torch.float32)
        self.register_buffer("mask", mask)
        self.attn_pool = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        self.d = d

    def forward(self, tokens):  # (B, 12, d)
        for layer in self.layers:
            tokens = layer(tokens, self.mask)
        w = torch.softmax(self.attn_pool(tokens).squeeze(-1), dim=1)
        pooled = (tokens * w.unsqueeze(-1)).sum(1)
        return pooled, tokens
