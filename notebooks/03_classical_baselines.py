"""LA-HQNN stage 03 — classical deep baselines on PTB-XL (multi-lead encoders).

Five architectures × N seeds, official folds 1-8 / 9 / 10. Each run writes its
metrics and test predictions so later stages can do paired statistics.
"""
import json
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
from lahqnn import SUPERCLASSES
from lahqnn.config import environment
from lahqnn.harness import prepare, split_indices, take, write_json
from lahqnn.metrics import aggregate_seeds
from lahqnn.models import MultiLeadClassifier
from lahqnn.train import ECGDataset, train_model, seed_everything

CONFIG = {
    "stage": "03_classical_baselines",
    "models": ["cnn", "resnet", "seresnet", "gru", "transformer"],
    "seeds": [0, 1, 2, 3, 4],
    "epochs": 35,
    "batch_size": 128,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "d": 96,
    "patience": 8,
    "limit": None,
    "pilot": False,          # measure epoch cost before committing GPU hours
    "time_budget_min": 480,
}
OUT = Path("/kaggle/working")


def main():
    cfg = dict(CONFIG)
    if cfg["pilot"]:
        cfg.update({"models": ["resnet"], "seeds": [0], "epochs": 2, "limit": 2000})
        print("PILOT MODE: measuring step cost only", flush=True)
    X, y, meta = prepare(limit=cfg["limit"])
    idx = split_indices(meta)
    print({k: len(v) for k, v in idx.items()}, flush=True)
    Xtr, ytr = take(X, idx["train"]), y[idx["train"]]
    Xva, yva = take(X, idx["val"]), y[idx["val"]]
    Xte, yte = take(X, idx["test"]), y[idx["test"]]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()

    results, runs = {}, {}
    t_run = time.time()
    for name in cfg["models"]:
        per_seed = []
        for seed in cfg["seeds"]:
            if (time.time() - t_run) / 60 > cfg["time_budget_min"]:
                print(f"time budget reached; skipping {name} s{seed}", flush=True)
                continue
            key = f"{name}_s{seed}"
            t0 = time.time()
            try:
                seed_everything(seed)
                model = MultiLeadClassifier(encoder=name, d=cfg["d"])
                model, out = train_model(
                    model,
                    ECGDataset(Xtr, ytr),
                    ECGDataset(Xva, yva),
                    ECGDataset(Xte, yte),
                    epochs=cfg["epochs"],
                    batch_size=cfg["batch_size"],
                    lr=cfg["lr"],
                    weight_decay=cfg["weight_decay"],
                    patience=cfg["patience"],
                    amp=True,
                    class_weights=pos_weight,
                )
                m = {k: v for k, v in out.items()
                     if k not in ("test_predictions", "test_labels")}
                m["seconds"] = round(time.time() - t0, 1)
                m["seed"] = seed
                m["model"] = name
                per_seed.append(m)
                np.savez(OUT / f"pred_{key}.npz", prob=out["test_predictions"],
                         y=out["test_labels"])
                write_json(OUT / f"run_{key}.json", m)
                print(f"{key}: test_auc={m['test']['macro_auc']:.4f} "
                      f"({m['seconds']/60:.1f} min)", flush=True)
            except Exception:
                print(f"{key} FAILED\n{traceback.format_exc()[-1500:]}", flush=True)
                per_seed.append({"model": name, "seed": seed, "error": True})
        good = [r for r in per_seed if "test" in r]
        if good:
            results[name] = {
                "macro_auc_test": aggregate_seeds([{"macro_auc": r["test"]["macro_auc"],
                                                    "macro_f1": r["test"]["macro_f1"]}
                                                   for r in good]),
                "runs": per_seed,
            }
        torch.cuda.empty_cache()

    write_json(OUT / "baselines.json", {
        "config": cfg,
        "environment": environment(),
        "dataset": "physionet/ptbxl-electrocardiography-database",
        "split": {"train_folds": list(range(1, 9)), "val": 9, "test": 10},
        "results": results,
    })
    for name, r in results.items():
        a = r["macro_auc_test"]["macro_auc"]
        print(f"{name:12s} AUC {a['mean']:.4f} +/- {a['std']:.4f}")


if __name__ == "__main__":
    main()
