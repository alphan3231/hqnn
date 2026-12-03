"""LA-HQNN stage 11 — quantum hardware noise and finite-shot readout.

Two complementary probes on frozen lead-aware features:

A. Depolarising noise: the circuit is *trained* on a density-matrix simulator
   (`default.mixed`) with per-gate depolarising channels.
B. Finite shots: the circuit is trained analytically, then *evaluated* with
   sampled expectation values. Parameter-shift cannot differentiate broadcast
   tapes, so shot noise is measured at inference — which is also the regime that
   matters for hardware deployment.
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
from lahqnn.config import environment  # noqa: E402
from lahqnn.harness import artifacts_root, ensure_deps, prepare, split_indices, write_json  # noqa: E402
from lahqnn.metrics import evaluate  # noqa: E402
from lahqnn.quantum import QuantumHead  # noqa: E402
from lahqnn.sweep import run_head_grid  # noqa: E402
from lahqnn.train import ArrayDataset, seed_everything, train_model  # noqa: E402

CONFIG = {
    "stage": "11_quantum_noise",
    "qubits": [4, 6],
    "depth": 2,
    "topo": "ring",
    "noise_p": [0.001, 0.005, 0.01, 0.02],
    "shots": [1024, 4096],
    "epochs": 20,
    "batch_size": 256,
    "lr": 3e-3,
    "patience": 8,
    "seeds": [0, 1, 2],
    "limit": None,
    "time_budget_min": 420,
}
OUT = Path("/kaggle/working")


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    ARTIFACTS = artifacts_root()
    h = np.load(ARTIFACTS / "frozen_features.npz")["h"]
    X, y, meta = prepare(limit=CONFIG["limit"])
    idx = split_indices(meta)
    d = h.shape[1]
    ytr = y[idx["train"]]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()
    splits = {"train": (h[idx["train"]], y[idx["train"]]),
              "val": (h[idx["val"]], y[idx["val"]]),
              "test": (h[idx["test"]], y[idx["test"]])}

    results = {}

    # ---- A. depolarising noise, trained under noise
    grid = [{"n_qubits": nq, "noise_p": p, "label": f"depol{p}"}
            for nq in CONFIG["qubits"] for p in CONFIG["noise_p"]]
    grid.append({"n_qubits": CONFIG["qubits"][0], "noise_p": 0.0, "label": "ideal"})

    def make_noisy(cfg):
        return QuantumHead(d, 5, cfg["n_qubits"], CONFIG["depth"], CONFIG["topo"],
                           backend="default.mixed" if cfg["noise_p"] > 0 else "lightning.qubit",
                           noise_p=cfg["noise_p"])

    results["depolarising"] = run_head_grid(
        make_noisy, splits, grid, seeds=CONFIG["seeds"], epochs=CONFIG["epochs"],
        batch_size=CONFIG["batch_size"], lr=CONFIG["lr"],
        patience=CONFIG["patience"], class_weights=pos_weight, device="cpu",
        out_dir=OUT, tag_fn=lambda c: f"q{c['n_qubits']}_{c['label']}",
        time_budget_min=CONFIG["time_budget_min"],
    )

    # ---- B. finite-shot inference on an analytically trained head
    shot_res = {}
    test_h, test_y = splits["test"]
    test_t = torch.from_numpy(test_h).float()
    for nq in CONFIG["qubits"]:
        for seed in CONFIG["seeds"]:
            seed_everything(seed)
            head = QuantumHead(d, 5, nq, CONFIG["depth"], CONFIG["topo"],
                               backend="lightning.qubit")
            head, _ = train_model(
                head, ArrayDataset(*splits["train"]), ArrayDataset(*splits["val"]),
                None, epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
                lr=CONFIG["lr"], patience=CONFIG["patience"], device="cpu",
                num_workers=0, amp=False, class_weights=pos_weight,
                log=lambda *a, **k: None,
            )
            head.eval()
            with torch.no_grad():
                base = evaluate(test_y, torch.sigmoid(head(test_t)).numpy())
                shot_res.setdefault(f"q{nq}_analytic", []).append(
                    {"macro_auc": base["macro_auc"], "macro_f1": base["macro_f1"]})
                for shots in CONFIG["shots"]:
                    head.q.enable_eval_shots(shots)
                    probs = torch.sigmoid(head(test_t)).numpy()
                    head.q._eval_qnode = None
                    m = evaluate(test_y, probs)
                    shot_res.setdefault(f"q{nq}_shots{shots}", []).append(
                        {"macro_auc": m["macro_auc"], "macro_f1": m["macro_f1"]})
                    print(f"q{nq} shots={shots} seed{seed}: AUC {m['macro_auc']:.4f}",
                          flush=True)

    results["finite_shots"] = {
        k: {"macro_auc_test": {"macro_auc": {
            "mean": float(np.mean([r["macro_auc"] for r in v])),
            "std": float(np.std([r["macro_auc"] for r in v])),
            "n": len(v), "values": [r["macro_auc"] for r in v]}},
            "macro_f1": {"mean": float(np.mean([r["macro_f1"] for r in v])),
                         "std": float(np.std([r["macro_f1"] for r in v])),
                         "n": len(v)}}
        for k, v in shot_res.items()
    }

    write_json(OUT / "quantum_noise.json", {
        "config": CONFIG, "environment": environment(), "results": results,
        "protocol": ("A: trained under depolarising channels on default.mixed; "
                     "B: trained analytically, evaluated with finite shots"),
    })


if __name__ == "__main__":
    main()
