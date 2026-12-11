"""LA-HQNN-v2 stage 22 — joint training of the lead-preserving model.

Stages 15–16 freeze the v1 backbone and train only the readout, which is the
clean way to compare heads but caps absolute performance: the per-lead tokens
were produced by a backbone optimised for v1's pooled attention head. This stage
trains the whole thing end to end — shared lead encoder plus the v2 head — so the
manuscript's architecture can be compared with the v1 joint numbers at the same
level of supervision.

Three arms share the encoder, the split, the schedule and the seed list; only the
interaction structure inside the head differs.
"""
import json
import sys
import time
import traceback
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
from lahqnn.encoders import build_encoder  # noqa: E402
from lahqnn.harness import (artifacts_root, ensure_deps, prepare, split_indices,  # noqa: E402
                            take, write_json)
from lahqnn.metrics import aggregate_seeds  # noqa: E402
from lahqnn.models_v2 import (LAHQNNv2, best_hidden_for, build_v2_head,  # noqa: E402
                              count_params)
from lahqnn.train import ECGDataset, seed_everything, train_model  # noqa: E402

CONFIG = {
    "stage": "22_v2_joint",
    "encoder": "resnet",
    "d": 96,
    "depth": 2,
    "topology": "physiological",
    "kinds": ["quantum", "classical_relational", "classical_flat"],
    "seeds": [0, 1, 2],
    "epochs": 20,
    "batch_size": 128,
    "lr": 5e-4,
    "patience": 8,
    "backend": "default.qubit",
    "time_budget_min": 600,
}
OUT = Path("/kaggle/working")


def build(kind, d):
    """Encoder + v2 head; the classical relational arm is matched in capacity."""
    kw = {"topology": CONFIG["topology"], "depth": CONFIG["depth"],
          "backend": CONFIG["backend"]}
    target = count_params(build_v2_head("quantum", d, {**kw,
                                                       "share_edge_params": False}))
    if kind == "quantum":
        model = LAHQNNv2(build_encoder(CONFIG["encoder"], d=d, drop=0.1), d,
                         kind=kind, share_edge_params=False, **kw)
        return model, {"head_params": target}
    enc = build_encoder(CONFIG["encoder"], d=d, drop=0.1)
    if kind == "classical_relational":
        hidden, real = best_hidden_for(d, target, CONFIG["topology"])
        return (LAHQNNv2(enc, d, kind=kind, hidden=hidden, **kw),
                {"hidden": hidden, "quantum_head_params": target,
                 "head_params": real})
    return LAHQNNv2(enc, d, kind=kind, **kw), {"head_params": count_params(
        build_v2_head(kind, d, kw))}


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, y, meta = prepare()
    idx = split_indices(meta)
    ytr = y[idx["train"]]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()
    dsets = (ECGDataset(take(X, idx["train"]), ytr),
             ECGDataset(take(X, idx["val"]), y[idx["val"]]),
             ECGDataset(take(X, idx["test"]), y[idx["test"]]))

    # Resume: arms already reported by an earlier run of this stage are kept,
    # so a failure in one arm (e.g. the quantum one) does not force the cheap
    # arms to be retrained.
    results, pending, params = {}, [], {}
    prev_path = artifacts_root() / "v2_joint.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text())
        for kind, entry in prev.get("results", {}).items():
            if kind in CONFIG["kinds"] and entry.get("macro_auc_test"):
                results[kind] = entry
                params[kind] = prev.get("params", {}).get(kind, {})
                print(f"{kind}: reused from the previous run", flush=True)
        if prev.get("params"):
            params = {**prev["params"], **params}

    t0 = time.time()
    for kind in CONFIG["kinds"]:
        if kind in results:
            continue
        per_seed = []
        for seed in CONFIG["seeds"]:
            if (time.time() - t0) / 60 > CONFIG["time_budget_min"]:
                pending.append(f"{kind}_s{seed}")
                continue
            key = f"v2joint_{kind}_s{seed}"
            ts = time.time()
            try:
                seed_everything(seed)
                model, pinfo = build(kind, CONFIG["d"])
                params[kind] = {**pinfo, "total": count_params(model.head)}
                model, out = train_model(
                    model, *dsets, epochs=CONFIG["epochs"],
                    batch_size=CONFIG["batch_size"], lr=CONFIG["lr"],
                    patience=CONFIG["patience"], class_weights=pos_weight,
                    amp=kind != "quantum", device=device,
                )
                m = {k: v for k, v in out.items()
                     if k not in ("test_predictions", "test_labels")}
                m.update({"seed": seed, "seconds": round(time.time() - ts, 1)})
                per_seed.append(m)
                np.savez(OUT / f"pred_{key}.npz", prob=out["test_predictions"],
                         y=out["test_labels"])
                print(f"{key}: test AUC {m['test']['macro_auc']:.4f} "
                      f"({m['seconds'] / 60:.1f} min)", flush=True)
            except Exception:
                print(f"{key} FAILED\n{traceback.format_exc()[-1200:]}", flush=True)
                per_seed.append({"error": True, "seed": seed})
            torch.cuda.empty_cache()

        good = [r for r in per_seed if "test" in r]
        if good:
            results[kind] = {
                "config": {"kind": kind},
                "macro_auc_test": aggregate_seeds(
                    [{"macro_auc": r["test"]["macro_auc"],
                      "macro_f1": r["test"]["macro_f1"]} for r in good]),
                "runs": per_seed,
            }
            a = results[kind]["macro_auc_test"]["macro_auc"]
            print(f"{kind}: {a['mean']:.4f} +/- {a['std']:.4f}", flush=True)

    write_json(OUT / "v2_joint.json", {
        "config": CONFIG, "environment": environment(), "params": params,
        "protocol": "end-to-end training of the shared lead encoder together with "
                    "the v2 head; frozen-backbone results are stages 15/16",
        "results": results, "pending": pending,
        "wall_clock_min": round((time.time() - t0) / 60, 1),
    })
    if pending:
        print("PENDING (rerun to complete):", pending)


if __name__ == "__main__":
    main()
