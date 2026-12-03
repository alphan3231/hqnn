"""LA-HQNN stage 12 — ablation backbones and features.

Each ablation variant retrains its own backbone (never reusing an encoder trained
under a different architecture) and exports its frozen features. Readouts are
trained in stage 12b on CPU so this GPU job stays short and resumable.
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
from lahqnn.train import ECGDataset, seed_everything, train_model

CONFIG = {
    "stage": "12_ablation_studies",
    # encoder identity (cnn vs resnet vs seresnet) x lead-graph topology,
    # trimmed to the informative set: no graph, anatomical, complete graph
    "encoders": ["cnn", "resnet", "seresnet"],
    "graph_topos": ["none", "anatomical", "full"],
    "skip": [("cnn", "none"), ("cnn", "full"), ("seresnet", "none"), ("seresnet", "full")],
    "epochs_backbone": 25,
    "n_qubits": 6,
    "depth": 2,
    "seeds": [0, 1, 2],
    "head": {"epochs": 100, "batch_size": 128, "lr": 3e-3, "patience": 12},
    "time_budget_min": 420,
    "limit": None,
}
OUT = Path("/kaggle/working")
ARTIFACTS = artifacts_root()


@torch.no_grad()
def extract(model, X, device, batch=256):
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
    ytr_all = y[idx["train"]]
    pos_weight = ((1 - ytr_all.mean(0)) / (ytr_all.mean(0) + 1e-6)).tolist()

    results_path = OUT / "ablation.json"
    results = {}
    if results_path.exists():
        import json

        results = json.loads(results_path.read_text())
    t_start = time.time()

    for enc in CONFIG["encoders"]:
        for topo in CONFIG["graph_topos"]:
            if (enc, topo) in CONFIG["skip"]:
                continue
            variant = f"{enc}_{topo}"
            if variant in results:
                print(f"skip {variant} (already done)", flush=True)
                continue
            elapsed = (time.time() - t_start) / 60
            if elapsed > CONFIG["time_budget_min"]:
                print(f"budget reached ({elapsed:.0f} min); stopping before {variant}",
                      flush=True)
                break
            print(f"variant {variant}", flush=True)
            feat_path = OUT / f"feat_{variant}.npz"
            promoted = ARTIFACTS / f"feat_{variant}.npz"
            if feat_path.exists():
                h = np.load(feat_path)["h"]
            elif promoted.exists():
                h = np.load(promoted)["h"]
            else:
                seed_everything(0)
                model = LAHQNN(encoder=enc, d=96, graph_layers=2,
                               topo_graph=topo, head="classical", n_qubits=CONFIG["n_qubits"])
                model, _ = train_model(
                    model,
                    ECGDataset(take(X, idx["train"]), ytr_all),
                    ECGDataset(take(X, idx["val"]), y[idx["val"]]),
                    ECGDataset(take(X, idx["test"]), y[idx["test"]]),
                    epochs=CONFIG["epochs_backbone"], batch_size=128, lr=1e-3,
                    patience=6, class_weights=pos_weight, amp=enc != "transformer",
                )
                h = extract(model, X, device)
                np.savez_compressed(feat_path, h=h)
                torch.save({"state_dict": model.state_dict()}, OUT / f"backbone_{variant}.pt")
            results[variant] = {"encoder": enc, "graph_topo": topo,
                                "feature_dim": int(h.shape[1]),
                                "seconds": round(time.time() - t_start, 1)}
            write_json(results_path, results)

    write_json(OUT / "ablation.json", results)
    print("variants done:", sorted(results))


if __name__ == "__main__":
    main()
