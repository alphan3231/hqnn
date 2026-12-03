"""LA-HQNN stage 09 — missing-lead robustness.

Lead masking is applied at the signal level (before the encoder), never to cached
features, so the network genuinely sees the degraded input. Covers single-lead
drops, limb-lead loss, precordial-lead loss and a minimal two-lead setting.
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
from lahqnn import LEADS
from lahqnn.config import environment
from lahqnn.harness import artifacts_root, ensure_deps, prepare, split_indices, take, write_json
from lahqnn.models import LAHQNN
from lahqnn.quantum import ClassicalHead, QuantumHead
from lahqnn.sweep import run_head_grid

CONFIG = {
    "stage": "09_missing_lead_robustness",
    "head": {"epochs": 25, "batch_size": 256, "lr": 3e-3, "patience": 8},
    "n_qubits": 6,
    "depth": 2,
    "topo": "ring",
    "seeds": [0, 1, 2],
    "backend": "default.qubit",
    "limit": None,
    "time_budget_min": 480,
}
OUT = Path("/kaggle/working")
ARTIFACTS = artifacts_root()

LIMB = ["I", "II", "III", "aVR", "aVL", "aVF"]
PRECORDIAL = ["V1", "V2", "V3", "V4", "V5", "V6"]


def keep_masks() -> dict[str, np.ndarray]:
    """Eight informative conditions rather than all 17 single-lead drops."""
    masks = {"all": list(LEADS)}
    for lead in ("V1", "V4", "II", "aVF"):
        masks[f"drop_{lead}"] = [l for l in LEADS if l != lead]
    masks["no_limb"] = PRECORDIAL
    masks["no_precordial"] = LIMB
    masks["two_lead"] = ["II", "V2"]
    masks["one_lead"] = ["II"]
    out = {}
    for name, kept in masks.items():
        m = np.zeros(len(LEADS), np.float32)
        for l in kept:
            m[LEADS.index(l)] = 1.0
        out[name] = m
    return out


@torch.no_grad()
def mask_features(model, X, mask, device, batch=256):
    model.eval().to(device)
    m = torch.from_numpy(mask).view(1, 12, 1).to(device)
    outs = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[s:s + batch], dtype=np.float32)).to(device)
        outs.append(model.features(xb * m).float().cpu().numpy())
    return np.concatenate(outs)


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    device = "cpu"  # encoder forward + small readouts are cheaper without GPU sync
    X, y, meta = prepare(limit=CONFIG["limit"])
    idx = split_indices(meta)
    model = LAHQNN(encoder="resnet", d=96, head="classical", n_qubits=6)
    model.load_state_dict(torch.load(ARTIFACTS / "backbone.pt", map_location="cpu")["state_dict"])
    model.freeze_encoder()

    ytr = y[idx["train"]]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()
    d = model.lead_encoder.d

    def make_head(cfg):
        if cfg["head"] == "quantum":
            return QuantumHead(d, 5, CONFIG["n_qubits"], CONFIG["depth"], CONFIG["topo"],
                               CONFIG["backend"])
        return ClassicalHead(d, 5, CONFIG["n_qubits"])

    results = {}
    for name, mask in keep_masks().items():
        print(f"condition {name}: {int(mask.sum())} leads", flush=True)
        h = mask_features(model, X, mask, device)
        splits = {"train": (h[idx["train"]], y[idx["train"]]),
                  "val": (h[idx["val"]], y[idx["val"]]),
                  "test": (h[idx["test"]], y[idx["test"]])}
        grid = [{"head": "quantum"}, {"head": "classical"}]
        res = run_head_grid(
            make_head, splits, grid, seeds=CONFIG["seeds"],
            epochs=CONFIG["head"]["epochs"], batch_size=CONFIG["head"]["batch_size"],
            lr=CONFIG["head"]["lr"], patience=CONFIG["head"]["patience"],
            class_weights=pos_weight, device=device, out_dir=OUT,
            time_budget_min=CONFIG["time_budget_min"],
            tag_fn=lambda c, n=name: f"{c['head']}_{n}",
        )
        results[name] = {"n_leads": int(mask.sum()), "heads": res}

    write_json(OUT / "missing_leads.json", {
        "config": CONFIG, "environment": environment(), "results": results,
        "protocol": "signal-level lead masking before the lead encoder",
    })


if __name__ == "__main__":
    main()
