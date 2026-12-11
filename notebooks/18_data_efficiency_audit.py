"""LA-HQNN stage 18 — audit: data efficiency with subset-trained encoders.

The v1 data-efficiency experiment (stage 08) froze one encoder trained on the
*full* training folds and only re-trained the readout on fractions. That
overstates low-data performance: at 5% the encoder had already seen 100% of the
training set. This stage retrains a separate backbone per fraction, so the
encoder itself only ever sees the subset, which is what a data-efficiency claim
requires.
"""
import sys
import time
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
from lahqnn.harness import artifacts_root, ensure_deps, prepare, split_indices, take, write_json  # noqa: E402
from lahqnn.models import LAHQNN  # noqa: E402
from lahqnn.quantum import ClassicalHead, QuantumHead  # noqa: E402
from lahqnn.sweep import run_head_grid  # noqa: E402
from lahqnn.train import ECGDataset, seed_everything, train_model  # noqa: E402

CONFIG = {
    "stage": "18_data_efficiency_audit",
    "fractions": [0.05, 0.25, 1.0],
    "seeds": [0, 1, 2],
    "n_qubits": 6,
    "depth": 2,
    "backend": "default.qubit",
    "backbone": {"epochs": 20, "batch_size": 128, "lr": 1e-3, "patience": 6},
    "head": {"epochs": 12, "batch_size": 256, "lr": 5e-3, "patience": 5},
    "time_budget_min": 480,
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


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, y, meta = prepare()
    idx = split_indices(meta)
    ytr_all = y[idx["train"]]
    pos_weight = ((1 - ytr_all.mean(0)) / (ytr_all.mean(0) + 1e-6)).tolist()

    cache = OUT / "de_audit_features.npz"
    results = {}
    t0 = time.time()
    for frac in CONFIG["fractions"]:
        if (time.time() - t0) / 60 > CONFIG["time_budget_min"]:
            print(f"budget reached before fraction {frac}", flush=True)
            break
        rng = np.random.default_rng(0)
        n = max(20, int(round(len(idx["train"]) * frac)))
        sub = np.sort(rng.choice(idx["train"], size=n, replace=False))

        feat_path = OUT / f"features_frac{frac}.npz"
        if feat_path.exists():
            h = np.load(feat_path)["h"]
            print(f"fraction {frac}: cached features", flush=True)
        else:
            # encoder trained ONLY on this subset
            seed_everything(0)
            model = LAHQNN(encoder="resnet", d=96, head="classical", n_qubits=6)
            model, _ = train_model(
                model,
                ECGDataset(take(X, sub), y[sub]),
                ECGDataset(take(X, idx["val"]), y[idx["val"]]),
                None,
                epochs=CONFIG["backbone"]["epochs"], batch_size=CONFIG["backbone"]["batch_size"],
                lr=CONFIG["backbone"]["lr"], patience=CONFIG["backbone"]["patience"],
                class_weights=pos_weight, amp=True, device=device,
            )
            h = pooled_features(model, X, device)
            np.savez_compressed(feat_path, h=h)
            print(f"fraction {frac}: encoder trained on {n} records", flush=True)

        d = h.shape[1]
        splits = {"train": (h[sub], y[sub]), "val": (h[idx["val"]], y[idx["val"]]),
                  "test": (h[idx["test"]], y[idx["test"]])}
        pw = ((1 - y[sub].mean(0)) / (y[sub].mean(0) + 1e-6)).tolist()

        def make_head(cfg):
            if cfg["kind"] == "quantum":
                return QuantumHead(d, 5, CONFIG["n_qubits"], CONFIG["depth"], "ring",
                                   CONFIG["backend"])
            return ClassicalHead(d, 5, CONFIG["n_qubits"])

        res = run_head_grid(
            make_head, splits, [{"kind": "quantum"}, {"kind": "classical"}],
            seeds=CONFIG["seeds"], epochs=CONFIG["head"]["epochs"],
            batch_size=CONFIG["head"]["batch_size"], lr=CONFIG["head"]["lr"],
            patience=CONFIG["head"]["patience"], class_weights=pw,
            device="cpu", out_dir=OUT, tag_fn=lambda c, f=frac: f"{c['kind']}_f{f}",
            time_budget_min=CONFIG["time_budget_min"],
        )
        results[str(frac)] = {"n_train": int(n), "heads": res}
        write_json(OUT / "data_efficiency_audit.json", {
            "config": CONFIG, "environment": environment(), "results": results,
        })

    write_json(OUT / "data_efficiency_audit.json", {
        "config": CONFIG, "environment": environment(),
        "protocol": "per-fraction backbone: the encoder never sees records outside "
                    "its own training subset",
        "results": results,
    })


if __name__ == "__main__":
    main()
