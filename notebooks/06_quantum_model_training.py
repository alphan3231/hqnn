"""LA-HQNN stage 06 — frozen-backbone protocol: classical vs quantum heads.

1. Train the lead-aware backbone (shared lead encoder + lead GAT) once with an
   architecture-matched classical head. Weights are freshly trained here; no
   prior checkpoint is reused.
2. Cache pooled lead-aware features for all records.
3. Sweep readouts (classical / quantum), qubit counts, seeds on frozen features.

Joint end-to-end training lives in stage 06b so sessions stay short.
"""
import sys
import time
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
from lahqnn.harness import artifacts_root, ensure_deps, prepare, split_indices, take, write_json
from lahqnn.models import LAHQNN
from lahqnn.quantum import ClassicalHead, QuantumHead
from lahqnn.sweep import run_head_grid
from lahqnn.train import ECGDataset, seed_everything, train_model

CONFIG = {
    "stage": "06_quantum_model_training",
    "encoder": "resnet",
    "d": 96,
    "graph_layers": 2,
    "graph_heads": 4,
    "qubits": [4, 6, 8],
    "depth": 2,
    "topologies": ["ring"],
    "seeds": [0, 1, 2, 3, 4],
    "backbone": {"epochs": 35, "batch_size": 128, "lr": 1e-3, "patience": 8, "seed": 0},
    "head": {"epochs": 25, "batch_size": 256, "lr": 3e-3, "patience": 8},
    "backend": "default.qubit",  # stage 00: fastest at these widths
    "head_device": "cpu",   # small circuits: CPU avoids per-step host/device sync
    "limit": None,
    "time_budget_min": 300,
}
OUT = Path("/kaggle/working")
ARTIFACTS = artifacts_root()


def train_or_load_backbone(X, y, idx, pos_weight):
    ckpt = OUT / "backbone.pt"
    model = LAHQNN(encoder=CONFIG["encoder"], d=CONFIG["d"],
                   graph_layers=CONFIG["graph_layers"], heads=CONFIG["graph_heads"],
                   head="classical", n_qubits=6)
    for cand in (ckpt, ARTIFACTS / "backbone.pt"):
        if cand.exists():
            model.load_state_dict(torch.load(cand, map_location="cpu")["state_dict"])
            print(f"backbone restored from {cand}", flush=True)
            return model, {"restored_from": str(cand)}

    t0 = time.time()
    seed_everything(CONFIG["backbone"]["seed"])
    model, out = train_model(
        model,
        ECGDataset(take(X, idx["train"]), y[idx["train"]]),
        ECGDataset(take(X, idx["val"]), y[idx["val"]]),
        ECGDataset(take(X, idx["test"]), y[idx["test"]]),
        epochs=CONFIG["backbone"]["epochs"],
        batch_size=CONFIG["backbone"]["batch_size"],
        lr=CONFIG["backbone"]["lr"],
        patience=CONFIG["backbone"]["patience"],
        class_weights=pos_weight,
        amp=True,
    )
    metrics = {"val": out["val"], "test": out["test"],
               "seconds": round(time.time() - t0, 1), "best_epoch": out["best_epoch"]}
    torch.save({"state_dict": model.state_dict(), "metrics": metrics}, ckpt)
    print(f"backbone trained in {metrics['seconds']/60:.1f} min, "
          f"test AUC {metrics['test']['macro_auc']:.4f}", flush=True)
    return model, metrics


@torch.no_grad()
def extract_features(model, X, batch=256, device="cuda"):
    model.eval().to(device)
    outs = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[s:s + batch], dtype=np.float32)).to(device)
        outs.append(model.features(xb).float().cpu().numpy())
    return np.concatenate(outs)


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, y, meta = prepare(limit=CONFIG["limit"])
    idx = split_indices(meta)
    ytr = y[idx["train"]]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()

    model, backbone_metrics = train_or_load_backbone(X, y, idx, pos_weight)

    feat_path = OUT / "frozen_features.npz"
    if feat_path.exists():
        h = np.load(feat_path)["h"]
        print(f"feature cache hit {h.shape}", flush=True)
    else:
        t0 = time.time()
        h = extract_features(model, X, device=device)
        np.savez_compressed(feat_path, h=h)
        print(f"features {h.shape} in {time.time()-t0:.0f}s", flush=True)

    d = h.shape[1]
    splits = {"train": (h[idx["train"]], y[idx["train"]]),
              "val": (h[idx["val"]], y[idx["val"]]),
              "test": (h[idx["test"]], y[idx["test"]])}

    def make_head(cfg):
        if cfg["head"] == "quantum":
            return QuantumHead(d, 5, cfg["n_qubits"], cfg["depth"], cfg["topo"],
                               CONFIG["backend"])
        return ClassicalHead(d, 5, cfg["n_qubits"])

    grid = []
    for nq in CONFIG["qubits"]:
        for topo in CONFIG["topologies"]:
            grid.append({"head": "quantum", "n_qubits": nq, "depth": CONFIG["depth"],
                         "topo": topo})
        grid.append({"head": "classical", "n_qubits": nq, "depth": 0, "topo": "none"})

    results = run_head_grid(
        make_head, splits, grid,
        seeds=CONFIG["seeds"],
        epochs=CONFIG["head"]["epochs"],
        batch_size=CONFIG["head"]["batch_size"],
        lr=CONFIG["head"]["lr"],
        patience=CONFIG["head"]["patience"],
        class_weights=pos_weight,
        device=CONFIG["head_device"],
        out_dir=OUT,
        time_budget_min=CONFIG["time_budget_min"],
        tag_fn=lambda c: (f"{c['head']}_q{c['n_qubits']}"
                          + (f"_d{c['depth']}_{c['topo']}" if c["head"] == "quantum" else "")),
    )

    write_json(OUT / "quantum_training.json", {
        "config": CONFIG,
        "environment": environment(),
        "backbone_metrics": backbone_metrics,
        "protocol": "frozen lead-encoder + lead GAT; readouts trained on cached features",
        "feature_dim": int(d),
        "results": results,
    })


if __name__ == "__main__":
    main()
