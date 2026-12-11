"""LA-HQNN-v2 heads and classical relational controls.

Every head here consumes the same object: `tokens` of shape (B, 12, d), the
per-lead embeddings produced by the frozen shared lead encoder. No pooling
happens before the quantum circuit; each lead keeps its own row until the
compressor turns it into one rotation angle.

Controls
--------
quantum            per-lead RY encoding -> RZZ on the topology -> 12 expectations
classical_relational  bilinear edge terms over the same 12 angles (edge-matched)
classical_flat        per-lead linear only, no edge terms (structure removed)

The relational control is the classical analogue of the circuit's interaction
term: it sees exactly the same compressed angles and exactly the same edge list.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from . import LEADS
from .quantum_v2 import LeadCompressor, LeadQuantumLayer
from .topology import build as build_topology


class QuantumV2Head(nn.Module):
    """compress each lead -> 12-qubit circuit -> linear readout over 5 classes."""

    def __init__(self, d_in, n_classes=5, depth=2, topology="physiological",
                 share_edge_params=False, backend="default.qubit", seed=None):
        super().__init__()
        self.compress = LeadCompressor(d_in, len(LEADS))
        self.q = LeadQuantumLayer(depth=depth, topology=topology,
                                  share_edge_params=share_edge_params,
                                  backend=backend, seed=seed)
        self.head = nn.Linear(len(LEADS), n_classes)

    def forward(self, tokens):
        angles = self.compress(tokens)
        return self.head(self.q(angles))

    def angles(self, tokens):
        return self.compress(tokens)


class ClassicalRelationalHead(nn.Module):
    """Classical counterpart: same angles, bilinear edge terms, no circuit."""

    def __init__(self, d_in, n_classes=5, topology="physiological", hidden=0):
        super().__init__()
        self.compress = LeadCompressor(d_in, len(LEADS))
        self.edges = build_topology(topology)
        self.node_bias = nn.Parameter(torch.zeros(len(LEADS)))
        self.edge_w = nn.Parameter(torch.zeros(max(1, len(self.edges))))
        self.use_edges = len(self.edges) > 0
        self.node = nn.Linear(len(LEADS), hidden) if hidden else None
        out_dim = hidden or len(LEADS)
        self.act = nn.GELU()
        self.head = nn.Linear(out_dim, n_classes)

    def _weight_matrix(self, dtype, device):
        """Symmetric 12x12 edge weights, built from the shared edge parameters."""
        rows = torch.tensor([i for i, _ in self.edges], device=device)
        cols = torch.tensor([j for _, j in self.edges], device=device)
        w = torch.zeros((len(LEADS), len(LEADS)), dtype=dtype, device=device)
        if self.use_edges:
            w = w.index_put((rows, cols), self.edge_w.to(dtype), accumulate=False)
            w = w + w.t()
        return w

    def forward(self, tokens):
        a = torch.tanh(self.compress(tokens))          # (B, 12) in [-1, 1]
        w = self._weight_matrix(a.dtype, a.device)
        # sum_j w_ij a_i a_j : the classical analogue of the RZZ interaction term
        out = a + self.node_bias + a * (a @ w.t())
        if self.node is not None:
            out = self.act(self.node(out))
        return self.head(out)


def build_v2_head(kind: str, d_in: int, cfg: dict | None = None) -> nn.Module:
    cfg = dict(cfg or {})
    if kind == "quantum":
        return QuantumV2Head(
            d_in, n_classes=cfg.get("n_classes", 5), depth=cfg.get("depth", 2),
            topology=cfg.get("topology", "physiological"),
            share_edge_params=cfg.get("share_edge_params", False),
            backend=cfg.get("backend", "default.qubit"), seed=cfg.get("seed"),
        )
    if kind == "classical_relational":
        return ClassicalRelationalHead(
            d_in, n_classes=cfg.get("n_classes", 5),
            topology=cfg.get("topology", "physiological"),
            hidden=cfg.get("hidden", 0),
        )
    if kind == "classical_flat":
        return ClassicalRelationalHead(
            d_in, n_classes=cfg.get("n_classes", 5), topology="none",
            hidden=cfg.get("hidden", 0),
        )
    raise KeyError(f"unknown v2 head {kind!r}")


def best_hidden_for(d_in: int, target_params: int, topology: str = "physiological",
                    max_hidden: int = 32) -> tuple[int, int]:
    """Smallest hidden width that brings the classical control closest to `target_params`."""
    best = (0, 10 ** 9)
    for h in range(max_hidden + 1):
        n = count_params(ClassicalRelationalHead(d_in, topology=topology, hidden=h))
        if abs(n - target_params) < best[1]:
            best = (h, abs(n - target_params))
    return best[0], count_params(ClassicalRelationalHead(d_in, topology=topology,
                                                         hidden=best[0]))


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class LAHQNNv2(nn.Module):
    """Jointly trainable variant: shared lead encoder + v2 head."""

    def __init__(self, encoder: nn.Module, d_in: int, kind: str = "quantum", **head_kw):
        super().__init__()
        self.lead_encoder = encoder
        self.head = build_v2_head(kind, d_in, head_kw)

    def tokens(self, x):  # (B,12,1000) -> (B,12,d)
        return self.lead_encoder(x)

    def forward(self, x):
        return self.head(self.tokens(x))
