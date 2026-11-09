"""Frozen-backbone head sweeps shared by stages 06-12."""
from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np

from .metrics import aggregate_seeds
from .train import ArrayDataset, seed_everything, train_model


def run_head_grid(
    make_head,
    splits,
    grid,
    *,
    seeds=(0, 1, 2, 3, 4),
    epochs=150,
    batch_size=128,
    lr=3e-3,
    patience=20,
    class_weights=None,
    device="cpu",
    out_dir=None,
    log=print,
    tag_fn=None,
    time_budget_min=None,
):
    """Train heads for every config in `grid` and seed; return aggregated metrics.

    make_head(cfg) -> nn.Module (a readout only, no encoder).
    splits = {"train": (h, y), "val": (...), "test": (...)}
    """
    htr, ytr = splits["train"]
    hva, yva = splits["val"]
    hte, yte = splits["test"]
    out_dir = Path(out_dir) if out_dir else None
    results = {}
    t0_all = time.time()
    for cfg in grid:
        if time_budget_min and (time.time() - t0_all) / 60 > time_budget_min:
            log(f"time budget {time_budget_min} min reached; stopping early "
                f"({len(results)}/{len(grid)} configurations done)")
            break
        tag = tag_fn(cfg) if tag_fn else "_".join(f"{k}{v}" for k, v in cfg.items())
        per_seed = []
        for seed in seeds:
            t0 = time.time()
            try:
                seed_everything(seed)
                head = make_head(cfg).to(device)
                head, out = train_model(
                    head,
                    ArrayDataset(htr, ytr),
                    ArrayDataset(hva, yva),
                    ArrayDataset(hte, yte),
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                    patience=patience,
                    device=device,
                    num_workers=0,
                    amp=False,
                    class_weights=class_weights,
                    log=lambda *a, **k: None,
                )
                m = {k: v for k, v in out.items()
                     if k not in ("test_predictions", "test_labels")}
                m.update({"seed": seed, "seconds": round(time.time() - t0, 1), **cfg})
                per_seed.append(m)
                if out_dir is not None:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    np.savez(out_dir / f"pred_{tag}_s{seed}.npz",
                             prob=out["test_predictions"], y=out["test_labels"])
                log(f"{tag} s{seed}: AUC {m['test']['macro_auc']:.4f} "
                    f"({m['seconds']:.0f}s)")
            except Exception:
                log(f"{tag} s{seed} FAILED\n{traceback.format_exc()[-900:]}")
                per_seed.append({"error": True, "seed": seed})
        good = [r for r in per_seed if "test" in r]
        if good:
            results[tag] = {
                "config": cfg,
                "macro_auc_test": aggregate_seeds(
                    [{"macro_auc": r["test"]["macro_auc"],
                      "macro_f1": r["test"]["macro_f1"]} for r in good]),
                "runs": per_seed,
            }
            a = results[tag]["macro_auc_test"]["macro_auc"]
            log(f"  -> {tag}: {a['mean']:.4f} +/- {a['std']:.4f}")
    return results
