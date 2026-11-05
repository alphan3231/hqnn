"""Model assembly: classical baselines and the LA-HQNN hybrid."""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import build_encoder, build_multilead
from .graph import LeadGraphEncoder
from .quantum import ClassicalHead, QuantumHead


class MultiLeadClassifier(nn.Module):
    """Classical baseline: one encoder over the 12 channels, linear head."""

    def __init__(self, encoder="resnet", d=128, n_classes=5, head_hidden=128, drop=0.1,
                 **enc_kw):
        super().__init__()
        self.encoder = build_multilead(encoder, d=d, **enc_kw)
        self.head = nn.Sequential(
            nn.Dropout(drop), nn.Linear(d, head_hidden), nn.GELU(),
            nn.Dropout(drop), nn.Linear(head_hidden, n_classes),
        )

    def forward(self, x):
        return self.head(self.encoder(x))


class LAHQNN(nn.Module):
    """Lead-aware hybrid: shared lead encoder -> lead GAT -> (quantum | classical) head."""

    def __init__(self, encoder="resnet", d=128, n_classes=5, graph_layers=2, heads=4,
                 topo_graph="anatomical", head="quantum", n_qubits=6, depth=2,
                 topo="ring", backend="lightning.qubit", shots=None, noise_p=0.0,
                 drop=0.1):
        super().__init__()
        self.lead_encoder = build_encoder(encoder, d=d, drop=drop)
        self.graph = LeadGraphEncoder(d, graph_layers, heads, topo_graph, drop)
        self.head_type = head
        if head == "quantum":
            self.head = QuantumHead(d, n_classes, n_qubits, depth, topo, backend, shots,
                                    noise_p)
        elif head == "classical":
            self.head = ClassicalHead(d, n_classes, n_qubits)
        else:
            raise ValueError(f"unknown head {head!r}")

    def features(self, x):
        pooled, _ = self.graph(self.lead_encoder(x))
        return pooled

    def forward(self, x):
        return self.head(self.features(x))

    def freeze_encoder(self):
        for p in self.lead_encoder.parameters():
            p.requires_grad_(False)
        for p in self.graph.parameters():
            p.requires_grad_(False)

    def attach_head(self, head, n_qubits=6, depth=2, topo="ring",
                    backend="lightning.qubit", shots=None, noise_p=0.0, n_classes=5):
        """Swap the readout on a trained/frozen backbone (classical <-> quantum)."""
        d = self.lead_encoder.d
        if head == "quantum":
            self.head = QuantumHead(d, n_classes, n_qubits, depth, topo, backend, shots,
                                    noise_p)
        elif head == "classical":
            self.head = ClassicalHead(d, n_classes, n_qubits)
        else:
            raise ValueError(f"unknown head {head!r}")
        self.head_type = head
        return self

    def trainable_groups(self):
        enc = list(self.lead_encoder.parameters()) + list(self.graph.parameters())
        return enc, list(self.head.parameters())


def build_model(cfg: dict) -> nn.Module:
    kind = cfg.get("model", "lahqnn")
    if kind == "multilead":
        return MultiLeadClassifier(**{k: v for k, v in cfg.items() if k != "model"})
    if kind == "lahqnn":
        return LAHQNN(**{k: v for k, v in cfg.items() if k != "model"})
    raise ValueError(f"unknown model {kind!r}")


def count_parameters(model: nn.Module) -> dict:
    out = {}
    for name in ("lead_encoder", "encoder", "graph", "head"):
        mod = getattr(model, name, None)
        if mod is not None:
            out[name] = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    out["total"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return out
