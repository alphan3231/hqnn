"""LA-HQNN stage 12b — ablation readouts on frozen variant features.

Consumes `feat_<encoder>_<topology>.npz` published by stage 12 and trains the
quantum and classical readouts for each ablation variant on CPU.
"""
import sys
import time
from pathlib import Path

import numpy as np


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
from lahqnn.quantum import ClassicalHead, QuantumHead  # noqa: E402
from lahqnn.sweep import run_head_grid  # noqa: E402

CONFIG = {
    "stage": "12b_ablation_heads",
    "variants": ["cnn_anatomical", "resnet_none", "resnet_anatomical",
                 "resnet_full", "seresnet_anatomical"],
    "n_qubits": 6,
    "depth": 2,
    "seeds": [0, 1, 2],
    "head": {"epochs": 25, "batch_size": 512, "lr": 3e-3, "patience": 6},
    "time_budget_min": 480,
    "limit": None,
}
OUT = Path("/kaggle/working")


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    ARTIFACTS = artifacts_root()
    X, y, meta = prepare(limit=CONFIG["limit"])
    idx = split_indices(meta)
    ytr = y[idx["train"]]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()

    results = {}
    t0 = time.time()
    for variant in CONFIG["variants"]:
        if (time.time() - t0) / 60 > CONFIG["time_budget_min"]:
            print(f"budget reached; {variant} and later left pending", flush=True)
            break
        for base in (OUT, ARTIFACTS):
            if (base / f"feat_{variant}.npz").exists():
                h = np.load(base / f"feat_{variant}.npz")["h"]
                break
        else:
            print(f"missing features for {variant}; skipping", flush=True)
            continue
        d = h.shape[1]
        splits = {"train": (h[idx["train"]], ytr),
                  "val": (h[idx["val"]], y[idx["val"]]),
                  "test": (h[idx["test"]], y[idx["test"]])}

        def make_head(cfg):
            if cfg["head"] == "quantum":
                return QuantumHead(d, 5, CONFIG["n_qubits"], CONFIG["depth"],
                                   "ring", "lightning.qubit")
            return ClassicalHead(d, 5, CONFIG["n_qubits"])

        res = run_head_grid(
            make_head, splits, [{"head": "quantum"}, {"head": "classical"}],
            seeds=CONFIG["seeds"], epochs=CONFIG["head"]["epochs"],
            batch_size=CONFIG["head"]["batch_size"], lr=CONFIG["head"]["lr"],
            patience=CONFIG["head"]["patience"], class_weights=pos_weight,
            device="cpu", out_dir=OUT,
            tag_fn=lambda c, v=variant: f"{c['head']}_{v}",
            time_budget_min=CONFIG["time_budget_min"],
        )
        results[variant] = {"feature_dim": int(d), "heads": res}
        write_json(OUT / "ablation.json", results)
        print(f"{variant}: done ({len(results)})", flush=True)

    write_json(OUT / "ablation.json", {"config": CONFIG,
                                       "environment": environment(),
                                       "variants": results})


if __name__ == "__main__":
    main()
