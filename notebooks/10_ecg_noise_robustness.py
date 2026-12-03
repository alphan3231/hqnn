"""LA-HQNN stage 10 — ECG signal-noise robustness.

Baseline wander, 50 Hz powerline, EMG and Gaussian noise are injected on the
already-cleaned signal, i.e. as residual artefacts that survive the training
pipeline (a 0.5-40 Hz band-pass would otherwise erase 50 Hz entirely). Features
are then recomputed through the frozen encoder, never read from a clean cache.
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
from lahqnn.models import LAHQNN
from lahqnn.preprocess import (add_baseline_wander, add_emg, add_gaussian,
                               add_powerline)

# strongest artefact level per family keeps the sweep inside one session
LEVELS = {"baseline_wander": [0.3], "powerline_50": [0.15],
          "gaussian_snr_db": [10.0], "emg": [0.15]}
from lahqnn.quantum import ClassicalHead, QuantumHead
from lahqnn.sweep import run_head_grid

CONFIG = {
    "stage": "10_ecg_noise_robustness",
    "head": {"epochs": 12, "batch_size": 512, "lr": 3e-3, "patience": 6},
    "n_qubits": 6,
    "depth": 2,
    "topo": "ring",
    "seeds": [0, 1, 2],
    "backend": "lightning.qubit",
    "limit": None,
    "time_budget_min": 480,
}
OUT = Path("/kaggle/working")
ARTIFACTS = artifacts_root()


def apply_noise(X, kind: str, level: float, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty_like(np.asarray(X, dtype=np.float32))
    step = 1000
    for s in range(0, len(X), step):
        xb = np.asarray(X[s:s + step], dtype=np.float32)
        if kind == "baseline_wander":
            xb = add_baseline_wander(xb, level, rng)
        elif kind == "powerline_50":
            xb = add_powerline(xb, level, 50.0, rng)
        elif kind == "gaussian_snr_db":
            xb = add_gaussian(xb, level, rng)
        elif kind == "emg":
            xb = add_emg(xb, level, rng)
        else:
            raise KeyError(kind)
        out[s:s + step] = xb  # cached X is already cleaned; noise is residual artefact
    return out


@torch.no_grad()
def features_of(model, X, device, batch=256):
    model.eval().to(device)
    outs = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[s:s + batch], dtype=np.float32)).to(device)
        outs.append(model.features(xb).float().cpu().numpy())
    return np.concatenate(outs)


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    device = "cpu"  # encoder forward + small readouts are cheaper without GPU sync
    X, y, meta = prepare(limit=CONFIG["limit"])
    idx = split_indices(meta)
    model = LAHQNN(encoder="resnet", d=96, head="classical", n_qubits=6)
    model.load_state_dict(torch.load(ARTIFACTS / "backbone.pt", map_location="cpu")["state_dict"])
    model.freeze_encoder()
    d = model.lead_encoder.d
    ytr = y[idx["train"]]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()

    def make_head(cfg):
        if cfg["head"] == "quantum":
            return QuantumHead(d, 5, CONFIG["n_qubits"], CONFIG["depth"], CONFIG["topo"],
                               CONFIG["backend"])
        return ClassicalHead(d, 5, CONFIG["n_qubits"])

    results = {}
    for kind, levels in LEVELS.items():
        for level in levels:
            tag = f"{kind}_{level}"
            print(f"condition {tag}", flush=True)
            Xn = apply_noise(X, kind, level, seed=hash(tag) % 2**31)
            h = features_of(model, Xn, device)
            splits = {"train": (h[idx["train"]], y[idx["train"]]),
                      "val": (h[idx["val"]], y[idx["val"]]),
                      "test": (h[idx["test"]], y[idx["test"]])}
            res = run_head_grid(
                make_head, splits, [{"head": "quantum"}, {"head": "classical"}],
                seeds=CONFIG["seeds"], epochs=CONFIG["head"]["epochs"],
                batch_size=CONFIG["head"]["batch_size"], lr=CONFIG["head"]["lr"],
                patience=CONFIG["head"]["patience"], class_weights=pos_weight,
                device=device, out_dir=OUT,
                tag_fn=lambda c, t=tag: f"{c['head']}_{t}",
                    time_budget_min=CONFIG["time_budget_min"],
            )
            results[tag] = {"kind": kind, "level": level, "heads": res}
            # write after every condition so a cancelled session keeps its work
            write_json(OUT / "ecg_noise.json", {
                "config": CONFIG, "environment": environment(), "results": results,
            })

    write_json(OUT / "ecg_noise.json", {
        "config": CONFIG, "environment": environment(), "results": results,
    })


if __name__ == "__main__":
    main()
