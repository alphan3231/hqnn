"""LA-HQNN stage 06b — jointly trained hybrid models.

End-to-end fine-tuning of encoder + lead GAT + readout for the quantum head and
its architecture-matched classical control. Stops cleanly on a wall-clock budget
so a Kaggle session never dies mid-run; unfinished seeds are reported as pending.
"""
import sys
import time
import traceback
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
from lahqnn.harness import ensure_deps, prepare, split_indices, take, write_json
from lahqnn.metrics import aggregate_seeds
from lahqnn.models import LAHQNN
from lahqnn.train import ECGDataset, seed_everything, train_model

CONFIG = {
    "stage": "06b_joint_training",
    "heads": [
        {"head": "quantum", "n_qubits": 6, "depth": 2, "topo": "ring"},
        {"head": "classical", "n_qubits": 6},
    ],
    "encoder": "resnet",
    "d": 96,
    "seeds": [0, 1, 2, 3, 4],
    "epochs": 20,
    "batch_size": 128,
    "lr": 5e-4,
    "patience": 8,
    "backend": "default.qubit",  # stage 00: fastest at these circuit widths
    "time_budget_min": 420,
    "limit": None,
}
OUT = Path("/kaggle/working")


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, y, meta = prepare(limit=CONFIG["limit"])
    idx = split_indices(meta)
    ytr = y[idx["train"]]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()
    Xtr, Xva, Xte = (take(X, idx["train"]), take(X, idx["val"]), take(X, idx["test"]))
    dsets = (ECGDataset(Xtr, ytr), ECGDataset(Xva, y[idx["val"]]),
             ECGDataset(Xte, y[idx["test"]]))

    t_start = time.time()
    results, pending = {}, []
    for hcfg in CONFIG["heads"]:
        tag = (f"{hcfg['head']}_q{hcfg['n_qubits']}"
               + (f"_d{hcfg['depth']}_{hcfg['topo']}" if hcfg["head"] == "quantum" else ""))
        per_seed = []
        for seed in CONFIG["seeds"]:
            elapsed = (time.time() - t_start) / 60
            if elapsed > CONFIG["time_budget_min"]:
                pending.append(f"{tag}_s{seed}")
                continue
            key = f"joint_{tag}_s{seed}"
            t0 = time.time()
            try:
                seed_everything(seed)
                model = LAHQNN(encoder=CONFIG["encoder"], d=CONFIG["d"], head=hcfg["head"],
                               n_qubits=hcfg["n_qubits"], depth=hcfg.get("depth", 1),
                               topo=hcfg.get("topo", "ring"), backend=CONFIG["backend"])
                model, out = train_model(
                    model, *dsets,
                    epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
                    lr=CONFIG["lr"], patience=CONFIG["patience"],
                    class_weights=pos_weight, amp=hcfg["head"] == "classical",
                    device=device,
                )
                m = {k: v for k, v in out.items()
                     if k not in ("test_predictions", "test_labels")}
                m.update({"seed": seed, "seconds": round(time.time() - t0, 1), **hcfg})
                per_seed.append(m)
                np.savez(OUT / f"pred_{key}.npz", prob=out["test_predictions"],
                         y=out["test_labels"])
                torch.save({"state_dict": model.state_dict(), "config": hcfg},
                           OUT / f"ckpt_{key}.pt")
                print(f"{key}: test AUC {m['test']['macro_auc']:.4f} "
                      f"({m['seconds']/60:.1f} min)", flush=True)
            except Exception:
                print(f"{key} FAILED\n{traceback.format_exc()[-1200:]}", flush=True)
                per_seed.append({"error": True, "seed": seed})
            torch.cuda.empty_cache()
        good = [r for r in per_seed if "test" in r]
        if good:
            results[tag] = {
                "macro_auc_test": aggregate_seeds(
                    [{"macro_auc": r["test"]["macro_auc"],
                      "macro_f1": r["test"]["macro_f1"]} for r in good]),
                "runs": per_seed,
            }
            a = results[tag]["macro_auc_test"]["macro_auc"]
            print(f"{tag}: {a['mean']:.4f} +/- {a['std']:.4f}", flush=True)

    write_json(OUT / "joint_training.json", {
        "config": CONFIG, "environment": environment(), "results": results,
        "pending": pending,
        "wall_clock_min": round((time.time() - t_start) / 60, 1),
    })
    if pending:
        print("PENDING (rerun to complete):", pending)


if __name__ == "__main__":
    main()
