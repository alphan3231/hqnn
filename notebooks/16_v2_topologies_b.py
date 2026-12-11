"""LA-HQNN-v2 stage 16 — entanglement topology sweep (part A).

Same twelve-qubit register, same measurement count, same training budget; only
the edge list changes. Edge parameters are shared within a layer here, so the
parameter count is *identical* across topologies (depth scalars), which isolates
connectivity rather than capacity.

Parts A/B/C split the seven topologies across independent Kaggle jobs.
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
from lahqnn.harness import artifacts_root, ensure_deps, write_json  # noqa: E402
from lahqnn.models_v2 import build_v2_head, count_params  # noqa: E402
from lahqnn.sweep import run_head_grid  # noqa: E402
from lahqnn.topology import describe  # noqa: E402

CONFIG = {
    "stage": "16_v2_topologies_b",
    "topologies": ["random", "degree_preserving_random"],
    "depth": 2,
    "share_edge_params": True,
    "seeds": [0, 1, 2],
    "head": {"epochs": 8, "batch_size": 256, "lr": 5e-3, "patience": 4},
    "backend": "default.qubit",
    "time_budget_min": 600,
}
OUT = Path("/kaggle/working")
ARTIFACTS = artifacts_root()


def load_tokens():
    """Use the tokens promoted by stage 15, or rebuild them from the backbone."""
    p = ARTIFACTS / "lead_tokens.npz"
    if not p.exists():
        import torch as _torch
        from lahqnn.harness import prepare, split_indices
        from lahqnn.models import LAHQNN

        X, y, meta = prepare()
        model = LAHQNN(encoder="resnet", d=96, head="classical", n_qubits=6)
        model.load_state_dict(_torch.load(ARTIFACTS / "backbone.pt",
                                          map_location="cpu")["state_dict"])
        model.eval().to("cpu")
        outs = []
        with _torch.no_grad():
            for s in range(0, len(X), 256):
                xb = _torch.from_numpy(np.asarray(X[s:s + 256], dtype=np.float32))
                outs.append(model.lead_encoder(xb).float().numpy())
        tokens = np.concatenate(outs)
        idx = split_indices(meta)
        split = np.zeros(len(meta), np.int8)
        split[idx["val"]] = 1
        split[idx["test"]] = 2
        np.savez_compressed(OUT / "lead_tokens.npz", tokens=tokens.astype(np.float16),
                            y=y.astype(np.float32),
                            patient_id=meta["patient_id"].to_numpy(np.int64), split=split)
        return tokens, y, split, tokens.shape[-1]
    d = np.load(p)
    return d["tokens"], d["y"], d["split"], d["tokens"].shape[-1]


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    tokens, y, split, d_in = load_tokens()
    splits = {"train": (tokens[split == 0], y[split == 0]),
              "val": (tokens[split == 1], y[split == 1]),
              "test": (tokens[split == 2], y[split == 2])}
    ytr = splits["train"][1]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()

    results, meta = {}, {}
    for topo in CONFIG["topologies"]:
        head = build_v2_head("quantum", d_in, {
            "topology": topo, "depth": CONFIG["depth"],
            "share_edge_params": CONFIG["share_edge_params"],
            "backend": CONFIG["backend"]})
        meta[topo] = {**describe(topo), "params": count_params(head)}
        print(f"{topo}: edges={len(meta[topo]['edges'])} params={meta[topo]['params']}",
              flush=True)

    grid = [{"topology": t} for t in CONFIG["topologies"]]
    results = run_head_grid(
        lambda cfg: build_v2_head("quantum", d_in, {
            "topology": cfg["topology"], "depth": CONFIG["depth"],
            "share_edge_params": CONFIG["share_edge_params"],
            "backend": CONFIG["backend"]}),
        splits, grid, seeds=CONFIG["seeds"], epochs=CONFIG["head"]["epochs"],
        batch_size=CONFIG["head"]["batch_size"], lr=CONFIG["head"]["lr"],
        patience=CONFIG["head"]["patience"], class_weights=pos_weight,
        device="cpu", out_dir=OUT, tag_fn=lambda c: c["topology"],
        time_budget_min=CONFIG["time_budget_min"],
    )

    write_json(OUT / "v2_topologies_b.json", {
        "config": CONFIG, "environment": environment(), "topologies": meta,
        "protocol": "12 qubits, one per lead, shared RZZ parameter per layer so the "
                    "parameter count is identical across topologies",
        "n_test": int(splits["test"][0].shape[0]),
        "results": results,
    })


if __name__ == "__main__":
    main()
