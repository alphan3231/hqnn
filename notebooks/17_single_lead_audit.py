"""LA-HQNN stage 17 — audit: single-lead anomaly with ten independent seeds.

The v1 study reported the quantum readout ahead of its classical control only in
the one-lead condition, on three seeds and a ~0.004 gap. That is inside the noise
floor of a three-seed comparison, so this stage repeats it with ten seeds on the
same masked inputs, keeping every other choice identical.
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
from lahqnn import LEADS  # noqa: E402
from lahqnn.config import environment  # noqa: E402
from lahqnn.harness import artifacts_root, ensure_deps, prepare, split_indices, write_json  # noqa: E402
from lahqnn.models import LAHQNN  # noqa: E402
from lahqnn.quantum import ClassicalHead, QuantumHead  # noqa: E402
from lahqnn.sweep import run_head_grid  # noqa: E402

CONFIG = {
    "stage": "17_single_lead_audit",
    "seeds": list(range(10)),
    "lead": "II",
    "n_qubits": 6,
    "depth": 2,
    "backend": "default.qubit",
    "head": {"epochs": 12, "batch_size": 256, "lr": 5e-3, "patience": 5},
    "time_budget_min": 300,
}
OUT = Path("/kaggle/working")


@torch.no_grad()
def masked_features(model, X, mask, device, batch=256):
    model.eval().to(device)
    m = torch.from_numpy(mask).view(1, 12, 1).to(device)
    outs = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[s:s + batch], dtype=np.float32)).to(device)
        outs.append(model.features(xb * m).float().cpu().numpy())
    return np.concatenate(outs)


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    ARTIFACTS = artifacts_root()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, y, meta = prepare()
    idx = split_indices(meta)

    model = LAHQNN(encoder="resnet", d=96, head="classical", n_qubits=6)
    model.load_state_dict(torch.load(ARTIFACTS / "backbone.pt", map_location="cpu")["state_dict"])
    model.freeze_encoder()

    mask = np.zeros(len(LEADS), np.float32)
    mask[LEADS.index(CONFIG["lead"])] = 1.0
    h = masked_features(model, X, mask, device)
    d = h.shape[1]

    splits = {"train": (h[idx["train"]], y[idx["train"]]),
              "val": (h[idx["val"]], y[idx["val"]]),
              "test": (h[idx["test"]], y[idx["test"]])}
    ytr = splits["train"][1]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()

    def make_head(cfg):
        if cfg["kind"] == "quantum":
            return QuantumHead(d, 5, CONFIG["n_qubits"], CONFIG["depth"], "ring",
                               CONFIG["backend"])
        return ClassicalHead(d, 5, CONFIG["n_qubits"])

    results = run_head_grid(
        make_head, splits, [{"kind": "quantum"}, {"kind": "classical"}],
        seeds=CONFIG["seeds"], epochs=CONFIG["head"]["epochs"],
        batch_size=CONFIG["head"]["batch_size"], lr=CONFIG["head"]["lr"],
        patience=CONFIG["head"]["patience"], class_weights=pos_weight,
        device="cpu", out_dir=OUT, tag_fn=lambda c: c["kind"],
        time_budget_min=CONFIG["time_budget_min"],
    )

    write_json(OUT / "single_lead_10seeds.json", {
        "config": CONFIG, "environment": environment(),
        "protocol": "signal-level masking to a single lead, frozen v1 backbone, "
                    "pooled lead-aware features, ten independent seeds",
        "results": results,
    })


if __name__ == "__main__":
    main()
