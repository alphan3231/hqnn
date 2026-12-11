"""LA-HQNN-v2 stage 15 — lead-preserving quantum readout, physiological topology.

Extracts per-lead embeddings from the frozen v1 backbone (identical lead encoder
for every model here), then compares three readouts on exactly those tensors:

    quantum               one qubit per lead, RY encoding, RZZ on lead anatomy
    classical_relational  bilinear edge terms on the same compressed angles
    classical_flat        per-lead linear only (structure removed)

No pooling happens before the circuit: each lead keeps its own row until the
compressor turns it into one rotation angle.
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
        return str(local)
    raise SystemExit("lahqnn-code dataset is not mounted at a known path")


sys.path.insert(0, _code_root())
from lahqnn.config import environment  # noqa: E402
from lahqnn.harness import artifacts_root, ensure_deps, prepare, split_indices, write_json  # noqa: E402
from lahqnn.models import LAHQNN  # noqa: E402
from lahqnn.models_v2 import best_hidden_for, build_v2_head, count_params  # noqa: E402
from lahqnn.sweep import run_head_grid  # noqa: E402

CONFIG = {
    "stage": "15_v2_main",
    "encoder": "resnet",
    "d": 96,
    "depth": 2,
    "topology": "physiological",
    "share_edge_params": False,
    "seeds": [0, 1, 2, 3, 4],
    "head": {"epochs": 12, "batch_size": 256, "lr": 5e-3, "patience": 5},
    "backend": "default.qubit",
    "time_budget_min": 480,
    "limit": None,
}
OUT = Path("/kaggle/working")


@torch.no_grad()
def extract_tokens(model, X, device, batch=256):
    model.eval().to(device)
    outs = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[s:s + batch], dtype=np.float32)).to(device)
        outs.append(model.lead_encoder(xb).float().cpu().numpy())
    return np.concatenate(outs)


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    ARTIFACTS = artifacts_root()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X, y, meta = prepare(limit=CONFIG["limit"])
    idx = split_indices(meta)

    bundle = OUT / "lead_tokens.npz"
    if bundle.exists():
        d = np.load(bundle)
        tokens, patient_id, split = d["tokens"], d["patient_id"], d["split"]
        y = d["y"]
        print("token cache hit", tokens.shape, flush=True)
    else:
        model = LAHQNN(encoder=CONFIG["encoder"], d=CONFIG["d"], head="classical",
                       n_qubits=6)
        model.load_state_dict(torch.load(ARTIFACTS / "backbone.pt",
                                         map_location="cpu")["state_dict"])
        t0 = time.time()
        tokens = extract_tokens(model, X, device)
        split = np.zeros(len(meta), np.int8)
        split[idx["val"]] = 1
        split[idx["test"]] = 2
        patient_id = meta["patient_id"].to_numpy(np.int64)
        np.savez_compressed(bundle, tokens=tokens.astype(np.float16), y=y.astype(np.float32),
                            patient_id=patient_id, split=split)
        print(f"tokens {tokens.shape} in {time.time()-t0:.0f}s", flush=True)

    d_in = tokens.shape[-1]
    splits = {"train": (tokens[split == 0], y[split == 0]),
              "val": (tokens[split == 1], y[split == 1]),
              "test": (tokens[split == 2], y[split == 2])}
    ytr = splits["train"][1]
    pos_weight = ((1 - ytr.mean(0)) / (ytr.mean(0) + 1e-6)).tolist()

    q_head = build_v2_head("quantum", d_in, {"topology": CONFIG["topology"],
                                             "depth": CONFIG["depth"],
                                             "share_edge_params": CONFIG["share_edge_params"],
                                             "backend": CONFIG["backend"]})
    q_params = count_params(q_head)
    hidden, rel_params = best_hidden_for(d_in, q_params, CONFIG["topology"])
    print(f"quantum params={q_params}  matched classical hidden={hidden} "
          f"params={rel_params}", flush=True)

    def make_head(cfg):
        if cfg["kind"] == "quantum":
            return build_v2_head("quantum", d_in, {
                "topology": CONFIG["topology"], "depth": CONFIG["depth"],
                "share_edge_params": CONFIG["share_edge_params"],
                "backend": CONFIG["backend"]})
        if cfg["kind"] == "classical_relational":
            return build_v2_head("classical_relational", d_in,
                                 {"topology": CONFIG["topology"], "hidden": hidden})
        return build_v2_head("classical_flat", d_in, {"topology": "none",
                                                      "hidden": hidden})

    grid = [{"kind": "quantum"}, {"kind": "classical_relational"},
            {"kind": "classical_flat"}]
    results = run_head_grid(
        make_head, splits, grid,
        seeds=CONFIG["seeds"], epochs=CONFIG["head"]["epochs"],
        batch_size=CONFIG["head"]["batch_size"], lr=CONFIG["head"]["lr"],
        patience=CONFIG["head"]["patience"], class_weights=pos_weight,
        device="cpu", out_dir=OUT, tag_fn=lambda c: c["kind"],
        time_budget_min=CONFIG["time_budget_min"],
    )

    write_json(OUT / "v2_main.json", {
        "config": CONFIG, "environment": environment(),
        "protocol": "frozen shared lead encoder; per-lead tokens -> per-lead qubit",
        "params": {"quantum": q_params, "classical_relational": rel_params,
                   "matched_hidden": hidden},
        "n_test": int(splits["test"][0].shape[0]),
        "results": results,
    })


if __name__ == "__main__":
    main()
