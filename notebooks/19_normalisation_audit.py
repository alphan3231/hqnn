"""LA-HQNN stage 19 — audit: per-lead vs per-record normalisation.

Per-lead z-scoring sets every lead to unit variance, which erases the voltage
ratio between leads — the quantity limb-lead and precordial amplitude criteria
depend on. This stage retrains the backbone under record-level standardisation
(amplitudes preserved) and re-measures the same readout comparison, so the cost
of that choice is quantified instead of assumed.
"""
import sys
from pathlib import Path

import numpy as np
import torch


def _code_root() -> str:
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
        return str(local)
    raise SystemExit("lahqnn-code dataset is not mounted at a known path")


sys.path.insert(0, _code_root())
from lahqnn.config import environment  # noqa: E402
from lahqnn.harness import ensure_deps, prepare, split_indices, take, write_json  # noqa: E402
from lahqnn.models import LAHQNN  # noqa: E402
from lahqnn.quantum import ClassicalHead, QuantumHead  # noqa: E402
from lahqnn.sweep import run_head_grid  # noqa: E402
from lahqnn.train import ECGDataset, seed_everything, train_model  # noqa: E402

CONFIG = {
    "stage": "19_normalisation_audit",
    # both modes in one run, so the pair is trained by the same code path with
    # the same schedule; a cross-run comparison would confound the mode with
    # whatever else changed in between
    "modes": ["record", "lead"],
    "seeds": [0, 1, 2],
    "n_qubits": 6,
    "depth": 2,
    "backend": "default.qubit",
    "backbone": {"epochs": 25, "batch_size": 128, "lr": 1e-3, "patience": 6},
    "head": {"epochs": 12, "batch_size": 256, "lr": 5e-3, "patience": 5},
    "time_budget_min": 360,
}
OUT = Path("/kaggle/working")


@torch.no_grad()
def pooled_features(model, X, device, batch=256):
    model.eval().to(device)
    outs = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[s:s + batch], dtype=np.float32)).to(device)
        outs.append(model.features(xb).float().cpu().numpy())
    return np.concatenate(outs)


def run_mode(mode, device):
    X, y, meta = prepare(mode=mode)
    idx = split_indices(meta)
    ytr = y[idx["train"]]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()

    feat_path = OUT / f"features_norm_{mode}.npz"
    backbone_auc = None
    if feat_path.exists():
        h = np.load(feat_path)["h"]
    else:
        seed_everything(0)
        model = LAHQNN(encoder="resnet", d=96, head="classical", n_qubits=6)
        model, out = train_model(
            model, ECGDataset(take(X, idx["train"]), ytr),
            ECGDataset(take(X, idx["val"]), y[idx["val"]]),
            ECGDataset(take(X, idx["test"]), y[idx["test"]]),
            epochs=CONFIG["backbone"]["epochs"],
            batch_size=CONFIG["backbone"]["batch_size"],
            lr=CONFIG["backbone"]["lr"], patience=CONFIG["backbone"]["patience"],
            class_weights=pos_weight, amp=True, device=device,
        )
        h = pooled_features(model, X, device)
        np.savez_compressed(feat_path, h=h)
        backbone_auc = float(out["test"]["macro_auc"])
        print(f"backbone trained with mode={mode}, test AUC {backbone_auc:.4f}",
              flush=True)

    d = h.shape[1]
    splits = {"train": (h[idx["train"]], ytr),
              "val": (h[idx["val"]], y[idx["val"]]),
              "test": (h[idx["test"]], y[idx["test"]])}

    def make_head(cfg):
        if cfg["kind"] == "quantum":
            return QuantumHead(d, 5, CONFIG["n_qubits"], CONFIG["depth"], "ring",
                               CONFIG["backend"])
        return ClassicalHead(d, 5, CONFIG["n_qubits"])

    res = run_head_grid(
        make_head, splits, [{"kind": "quantum"}, {"kind": "classical"}],
        seeds=CONFIG["seeds"], epochs=CONFIG["head"]["epochs"],
        batch_size=CONFIG["head"]["batch_size"], lr=CONFIG["head"]["lr"],
        patience=CONFIG["head"]["patience"], class_weights=pos_weight,
        device="cpu", out_dir=OUT, tag_fn=lambda c: f"{c['kind']}_{mode}",
        time_budget_min=CONFIG["time_budget_min"],
    )
    return {"backbone_test_auc": backbone_auc, "heads": res}


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    for mode in CONFIG["modes"]:
        results[mode] = run_mode(mode, device)
        write_json(OUT / "normalisation_audit.json", {
            "config": CONFIG, "environment": environment(), "results": results,
        })

    write_json(OUT / "normalisation_audit.json", {
        "config": CONFIG, "environment": environment(),
        "protocol": "identical pipeline and schedule; only the normalisation "
                    "changes (per-lead z vs per-record z)",
        "results": results,
    })


if __name__ == "__main__":
    main()
