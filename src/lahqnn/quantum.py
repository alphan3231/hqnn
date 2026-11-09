"""Variational quantum head (PennyLane / Torch, differentiable).

Config knobs: qubit count, circuit depth, entanglement topology, shot count and
an optional depolarising-noise model (density-matrix device).
"""
from __future__ import annotations

import math
import warnings

import torch
import torch.nn as nn

_QML = None
HAS_PENNYLANE = False


def get_qml():
    """Import PennyLane lazily.

    Dependency installation happens inside the Kaggle job, after this module is
    first imported; a module-level import would freeze HAS_PENNYLANE = False.
    """
    global _QML, HAS_PENNYLANE
    if _QML is None:
        try:
            import pennylane as _pennylane

            _QML, HAS_PENNYLANE = _pennylane, True
        except Exception:  # pragma: no cover - environment dependent
            HAS_PENNYLANE = False
    return _QML

TOPOLOGIES = ("linear", "ring", "all_to_all")


def _entangle(qml_mod, topo: str, n: int, reverse: bool):
    if topo == "linear":
        pairs = [(i, i + 1) for i in range(n - 1)]
    elif topo == "ring":
        pairs = [(i, (i + 1) % n) for i in range(n)]
    elif topo == "all_to_all":
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        raise ValueError(f"unknown topology {topo!r}")
    for i, j in pairs:
        (qml_mod.CNOT(wires=[i, j]) if not reverse else qml_mod.CNOT(wires=[j, i]))


def make_device(backend: str, n_qubits: int, shots=None, noise_p: float = 0.0):
    """Resolve a PennyLane device; raises with a clear message if unavailable."""
    qml = get_qml()
    if qml is None:
        raise RuntimeError("pennylane is not installed")
    if noise_p > 0:
        dev = qml.device("default.mixed", wires=n_qubits, shots=shots)
        return dev
    if backend == "lightning.gpu":
        try:
            return qml.device("lightning.gpu", wires=n_qubits, shots=shots)
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"lightning.gpu unavailable ({exc}); falling back to lightning.qubit")
            backend = "lightning.qubit"
    if backend == "lightning.qubit":
        try:
            return qml.device("lightning.qubit", wires=n_qubits, shots=shots)
        except Exception as exc:  # pragma: no cover - platform dependent
            warnings.warn(f"lightning.qubit unavailable ({exc}); using default.qubit")
            return qml.device("default.qubit", wires=n_qubits, shots=shots)
    if backend.startswith("qiskit"):
        try:
            return qml.device(backend, wires=n_qubits, shots=shots)
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"{backend} unavailable ({exc}); falling back to lightning.qubit")
            backend = "lightning.qubit"
    return qml.device(backend, wires=n_qubits, shots=shots)


def build_qnode(n_qubits, depth, topo="ring", backend="lightning.qubit", shots=None, noise_p=0.0):
    qml = get_qml()
    if qml is None:
        raise RuntimeError("pennylane is not installed")
    dev = make_device(backend, n_qubits, shots=shots, noise_p=noise_p)
    # finite-shot circuits cannot use the adjoint rule; parameter-shift is the
    # only differentiable estimator there
    if shots is not None:
        diff_method = "parameter-shift"
    elif noise_p > 0 or dev.name == "default.qubit":
        diff_method = "backprop"
    else:
        diff_method = "adjoint"

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        for layer in range(depth):
            for wire in range(n_qubits):
                qml.RY(weights[layer, wire, 0], wires=wire)
                qml.RZ(weights[layer, wire, 1], wires=wire)
                if noise_p > 0:
                    qml.DepolarizingChannel(noise_p, wires=wire)
            _entangle(qml, topo, n_qubits, reverse=bool(layer % 2))
            if noise_p > 0:
                for wire in range(n_qubits):
                    qml.DepolarizingChannel(noise_p, wires=wire)
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    return circuit


class QuantumLayer(nn.Module):
    """Angle-encode n_qubits features, run a VQC, return n_qubits expectations."""

    def __init__(self, n_qubits=6, depth=2, topo="ring", backend="lightning.qubit",
                 shots=None, noise_p=0.0):
        super().__init__()
        self.n_qubits, self.depth, self.topo = n_qubits, depth, topo
        self.weights = nn.Parameter(torch.empty(depth, n_qubits, 2))
        nn.init.uniform_(self.weights, -math.pi, math.pi)
        # non-trainable by default; re-created on .to(device) change
        self._qnode = build_qnode(n_qubits, depth, topo, backend, shots, noise_p)
        self._eval_qnode = None
        self.backend, self.shots, self.noise_p = backend, shots, noise_p

    def enable_eval_shots(self, shots):
        """Finite-shot evaluation path (inference only: parameter-shift cannot
        differentiate broadcasted tapes, so training stays analytic)."""
        self._eval_qnode = build_qnode(self.n_qubits, self.depth, self.topo,
                                       "lightning.qubit", shots=shots)
        return self

    def forward(self, angles):
        # CPU statevector/density-matrix devices cannot consume CUDA tensors; when
        # the host model lives on GPU we shuttle only the angles across. Autograd
        # carries the gradient through the copy, so joint training still works.
        qnode = self._eval_qnode if (
            self._eval_qnode is not None and not torch.is_grad_enabled()
        ) else self._qnode
        on_gpu = angles.is_cuda
        if on_gpu and self.backend != "lightning.gpu":
            out = qnode(angles.cpu(), self.weights.cpu())
        else:
            out = qnode(angles, self.weights)
        if isinstance(out, (list, tuple)):
            out = torch.stack(out, dim=-1)
        # simulators may promote to float64; keep the module dtype for the readout
        return out.to(device=angles.device, dtype=angles.dtype)

    def circuit_depth(self) -> int:
        return self.depth


class QuantumHead(nn.Module):
    """Encoder feature -> projection -> VQC -> linear readout over classes."""

    def __init__(self, d_in, n_classes=5, n_qubits=6, depth=2, topo="ring",
                 backend="lightning.qubit", shots=None, noise_p=0.0, hidden=None):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_in, hidden or 2 * n_qubits), nn.GELU(),
            nn.Linear(hidden or 2 * n_qubits, n_qubits), nn.Tanh(),
        )
        self.q = QuantumLayer(n_qubits, depth, topo, backend, shots, noise_p)
        self.head = nn.Linear(n_qubits, n_classes)

    def forward(self, h):
        angles = self.proj(h) * math.pi
        return self.head(self.q(angles))


class ClassicalHead(nn.Module):
    """Architecture-matched control: same projection width, no quantum circuit."""

    def __init__(self, d_in, n_classes=5, n_qubits=6, hidden=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden or 2 * n_qubits), nn.GELU(),
            nn.Linear(hidden or 2 * n_qubits, n_qubits), nn.GELU(),
            nn.Linear(n_qubits, n_classes),
        )

    def forward(self, h):
        return self.net(h)
