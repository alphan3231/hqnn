"""LA-HQNN stage 07 — qubit count and circuit depth scaling.

Trains quantum readouts on frozen lead-aware features across qubit counts,
depths and entanglement topologies to map where hybrid capacity saturates.
"""
import sys
from pathlib import Path

import numpy as np
import torch

def _code_root() -> str:
    """Find the mounted code package under either Kaggle input layout."""
    from pathlib import Path

    bases = [Path("/kaggle/input"), Path("/kaggle/input/datasets")]
    for base in bases:
        if not base.is_dir():
            continue
        for p in base.glob("*"):
            if (p / "lahqnn").is_dir():
                return str(p)
            if base.name == "datasets" and p.is_dir():
                for q in p.glob("*"):
                    if (q / "lahqnn").is_dir():
                        return str(q)
    local = Path(__file__).resolve().parents[1] / "src"
    if (local / "lahqnn").is_dir():
        return str(local)  # local development / analysis run
    raise SystemExit("lahqnn-code dataset is not mounted at a known path")


sys.path.insert(0, _code_root())
from lahqnn.config import environment
from lahqnn.harness import artifacts_root, ensure_deps, prepare, split_indices, write_json
from lahqnn.quantum import ClassicalHead, QuantumHead
from lahqnn.sweep import run_head_grid

CONFIG = {
    "stage": "07b_scaling_extra",
    # focused grid: one axis at a time instead of a full cartesian product
    "qubits": [4, 6, 8, 10, 12],
    "depths": [1, 2, 4],
    "topologies": ["linear", "ring", "all_to_all"],
    "seeds": [0, 1],
    "time_budget_min": 240,
    "head": {"epochs": 40, "batch_size": 512, "lr": 3e-3, "patience": 8},
    "backend": "lightning.qubit",
    "limit": None,
}
OUT = Path("/kaggle/working")
ARTIFACTS = artifacts_root()


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    device = "cpu"  # small readouts: no per-step host/device sync
    feat = ARTIFACTS / "frozen_features.npz"
    if not feat.exists():
        raise SystemExit("frozen_features.npz missing — run stage 06 first")
    h = np.load(feat)["h"]
    X, y, meta = prepare(limit=CONFIG["limit"])
    idx = split_indices(meta)
    ytr = y[idx["train"]]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()
    d = h.shape[1]
    splits = {"train": (h[idx["train"]], y[idx["train"]]),
              "val": (h[idx["val"]], y[idx["val"]]),
              "test": (h[idx["test"]], y[idx["test"]])}

    def make_head(cfg):
        return QuantumHead(d, 5, cfg["n_qubits"], cfg["depth"], cfg["topo"],
                           CONFIG["backend"])

    # second half of the scaling grid: the large registers, the depth axis and
    # the entanglement topology axis at a fixed 6-qubit register
    grid = [{"n_qubits": 10, "depth": 2, "topo": "ring"},
            {"n_qubits": 12, "depth": 2, "topo": "ring"}]
    grid += [{"n_qubits": 6, "depth": dp, "topo": "ring"} for dp in (1, 4)]
    grid += [{"n_qubits": 6, "depth": 2, "topo": tp} for tp in ("linear", "all_to_all")]
    uniq, seen = [], set()
    for g in grid:
        key = (g["n_qubits"], g["depth"], g["topo"])
        if key not in seen:
            seen.add(key); uniq.append(g)
    grid = uniq

    results = run_head_grid(
        make_head, splits, grid,
        seeds=CONFIG["seeds"],
        epochs=CONFIG["head"]["epochs"],
        batch_size=CONFIG["head"]["batch_size"],
        lr=CONFIG["head"]["lr"],
        patience=CONFIG["head"]["patience"],
        class_weights=pos_weight,
        device=device,
        out_dir=OUT,
        time_budget_min=CONFIG["time_budget_min"],
        tag_fn=lambda c: f"q{c['n_qubits']}_d{c['depth']}_{c['topo']}",
    )

    # parameter-matched classical control at the same readout width
    ctrl_grid = [{"n_qubits": nq} for nq in CONFIG["qubits"]]
    controls = run_head_grid(
        lambda cfg: ClassicalHead(d, 5, cfg["n_qubits"]),
        splits, ctrl_grid,
        seeds=CONFIG["seeds"],
        epochs=CONFIG["head"]["epochs"],
        batch_size=CONFIG["head"]["batch_size"],
        lr=CONFIG["head"]["lr"],
        patience=CONFIG["head"]["patience"],
        class_weights=pos_weight,
        device=device,
        out_dir=OUT,
        tag_fn=lambda c: f"classical_q{c['n_qubits']}",
    )

    write_json(OUT / "scaling.json", {
        "config": CONFIG, "environment": environment(),
        "quantum": results, "classical_controls": controls,
    })


if __name__ == "__main__":
    main()
