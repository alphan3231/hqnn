"""LA-HQNN-v2 quantum core: one qubit per ECG lead.

The v1 readout pooled twelve lead tokens into one vector and fed a generic VQC of
n_qubits <= 12. Here the lead identity is kept all the way into the circuit:

    z_l (d-dim, per lead)  --compress-->  a_l (one angle, per lead)
    qubit l  <-- RY(a_l)                       one lead per qubit, always 12
    repeated: RY/RZ per qubit, then RZZ on every edge of the chosen topology
    final fixed RY(pi/4) basis rotation  ->  <Z_l>, l = 1..12

The basis rotation is not cosmetic: RZZ is diagonal in the Z basis, so with a
plain Z readout its parameters would leave the measurement probabilities
untouched and the entangling parameters would receive no gradient. Rotating the
measurement basis before readout makes <Z> depend on the accumulated ZZ phases,
which is what `entangling_gradient_norm` asserts.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from . import LEADS
from .quantum import get_qml
from .topology import build as build_topology

BASIS_ANGLE = math.pi / 4


def _make_qnode(n_qubits, depth, edges, backend="default.qubit", shots=None,
                basis_angle=BASIS_ANGLE):
    qml = get_qml()
    if qml is None:
        raise RuntimeError("pennylane is not installed")
    dev = qml.device(backend, wires=n_qubits, shots=shots)
    diff_method = "backprop" if shots is None else "parameter-shift"
    edges = list(edges)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(angles, rot, rzz):
        # angles: (B, n)     rot: (depth, n, 2)   rzz: (depth, n_edges_used)
        n = n_qubits
        for wire in range(n):
            qml.RY(angles[..., wire], wires=wire)
        for layer in range(depth):
            for wire in range(n):
                qml.RY(rot[layer, wire, 0], wires=wire)
                qml.RZ(rot[layer, wire, 1], wires=wire)
            for e, (i, j) in enumerate(edges):
                qml.IsingZZ(rzz[layer, e], wires=[i, j])
        for wire in range(n):
            qml.RY(basis_angle, wires=wire)
        return [qml.expval(qml.PauliZ(w)) for w in range(n)]

    return circuit


class LeadQuantumLayer(nn.Module):
    """Twelve leads, twelve qubits, RZZ coupling on the given edge list."""

    def __init__(self, depth=2, topology="physiological", share_edge_params=False,
                 backend="default.qubit", shots=None, n_qubits=len(LEADS), seed=None,
                 edges=None, basis_angle=BASIS_ANGLE):
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth
        self.topology = topology
        self.edges = list(edges) if edges is not None else build_topology(topology)
        if self.edges and max(max(e) for e in self.edges) >= n_qubits:
            raise ValueError("edge list references a qubit outside the register")
        self.share_edge_params = share_edge_params
        self.backend = backend
        self.shots = shots
        self.rot = nn.Parameter(torch.empty(depth, n_qubits, 2))
        n_edge_params = 1 if share_edge_params else max(1, len(self.edges))
        self.rzz = nn.Parameter(torch.empty(depth, n_edge_params))
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        nn.init.uniform_(self.rot, -math.pi, math.pi)
        nn.init.uniform_(self.rzz, -math.pi, math.pi)
        if gen is not None:  # deterministic init independent of global RNG
            with torch.no_grad():
                self.rot.uniform_(-math.pi, math.pi, generator=gen)
                self.rzz.uniform_(-math.pi, math.pi, generator=gen)
        self._qnode = _make_qnode(n_qubits, depth, self.edges, backend, shots,
                                  basis_angle)

    def _rzz_vector(self) -> torch.Tensor:
        if self.share_edge_params:
            return self.rzz.expand(self.depth, max(1, len(self.edges)))
        return self.rzz

    def forward(self, angles):  # (B, 12) angles in radians
        # default.qubit and lightning.qubit are CPU simulators: a CUDA angle
        # tensor reaching them raises a device mismatch. The .cpu() copies are
        # differentiable, so gradients still reach the parameters on whatever
        # device the model lives on.
        device = angles.device
        if self.backend == "lightning.gpu":
            a, rot, rzz = angles, self.rot, self._rzz_vector()
        else:
            a, rot, rzz = angles.cpu(), self.rot.cpu(), self._rzz_vector().cpu()
        out = self._qnode(a, rot, rzz)
        if isinstance(out, (list, tuple)):
            out = torch.stack(out, dim=-1)
        return out.to(device=device, dtype=angles.dtype)

    # ------------------------------------------------------------------ audits
    def entangling_gradient_norm(self, angles: torch.Tensor) -> float:
        """||d mean(<Z>) / d rzz|| — zero if the readout ignores entanglement."""
        a = angles.detach().clone().requires_grad_(True)
        out = self(a).mean()
        g = torch.autograd.grad(out, self.rzz, retain_graph=False, allow_unused=True)[0]
        return float(g.norm()) if g is not None else 0.0

    def entanglement_sensitivity(self, angles: torch.Tensor) -> float:
        """Max |Δ<Z>| when only the RZZ parameters move."""
        with torch.no_grad():
            base = self(angles)
            old = self.rzz.detach().clone()
            self.rzz.add_(0.5)
            moved = self(angles)
            self.rzz.copy_(old)
        return float((moved - base).abs().max())


class LeadCompressor(nn.Module):
    """Compress each lead embedding independently: one angle per lead."""

    def __init__(self, d_in, n_leads=len(LEADS), gain=math.pi):
        super().__init__()
        self.linear = nn.Linear(d_in, 1)  # shared across leads, applied per lead
        self.gain = gain

    def forward(self, tokens):  # (B, 12, d) -> (B, 12) angles
        return self.gain * torch.tanh(self.linear(tokens).squeeze(-1))
