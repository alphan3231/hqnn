"""LA-HQNN stage 08 — data efficiency.

Trains frozen-backbone readouts on nested fractions of the training folds to test
whether the quantum readout learns with fewer labelled records than its
parameter-matched classical control.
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
from lahqnn.train import seed_everything

CONFIG = {
    "stage": "08_data_efficiency",
    "fractions": [0.05, 0.25, 1.00],
    "heads": [{"head": "quantum", "n_qubits": 6, "depth": 2, "topo": "ring"},
              {"head": "classical", "n_qubits": 6}],
    "seeds": [0, 1, 2],
    "epochs": 60,
    "batch_size": 512,
    "lr": 3e-3,
    "patience": 15,
    "backend": "lightning.qubit",
    "limit": None,
    "time_budget_min": 300,
}
OUT = Path("/kaggle/working")
ARTIFACTS = artifacts_root()


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    device = "cpu"
    h = np.load(ARTIFACTS / "frozen_features.npz")["h"]
    X, y, meta = prepare(limit=CONFIG["limit"])
    idx = split_indices(meta)
    d = h.shape[1]

    val = (h[idx["val"]], y[idx["val"]])
    test = (h[idx["test"]], y[idx["test"]])
    train_all = idx["train"]

    def make_head(cfg):
        if cfg["head"] == "quantum":
            return QuantumHead(d, 5, cfg["n_qubits"], cfg["depth"], cfg["topo"],
                               CONFIG["backend"])
        return ClassicalHead(d, 5, cfg["n_qubits"])

    results = {}
    for frac in CONFIG["fractions"]:
        rng = np.random.default_rng(0)
        n = int(round(len(train_all) * frac))
        n = max(n, 20)
        sub = np.sort(rng.choice(train_all, size=n, replace=False))
        ytr = y[sub]
        pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()
        splits = {"train": (h[sub], ytr), "val": val, "test": test}
        print(f"fraction {frac}: n={n}", flush=True)
        grid = [{**c, "fraction": frac} for c in CONFIG["heads"]]
        res = run_head_grid(
            make_head, splits, grid,
            seeds=CONFIG["seeds"], epochs=CONFIG["epochs"],
            batch_size=CONFIG["batch_size"], lr=CONFIG["lr"],
            patience=CONFIG["patience"], class_weights=pos_weight,
            device=device, out_dir=OUT,
            tag_fn=lambda c: (f"{c['head']}_{c.get('topo', 'none')}_f{frac}"),
            time_budget_min=CONFIG["time_budget_min"],
        )
        results[str(frac)] = {"n_train": n, "heads": res}

    write_json(OUT / "data_efficiency.json", {
        "config": CONFIG, "environment": environment(), "results": results,
    })


if __name__ == "__main__":
    main()
