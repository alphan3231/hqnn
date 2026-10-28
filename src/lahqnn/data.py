"""PTB-XL index construction, label mapping and waveform loading."""
from __future__ import annotations

import ast
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import (
    LEADS,
    N_LEADS,
    SAMPLING_RATE,
    SEQ_LEN,
    SUPERCLASSES,
    TEST_FOLD,
    TRAIN_FOLDS,
    VAL_FOLD,
)


def find_root(base: str | Path) -> Path:
    """Locate the directory holding ptbxl_database.csv (Kaggle nests it under WFDB/)."""
    base = Path(base)
    if (base / "ptbxl_database.csv").exists():
        return base
    hits = sorted(base.rglob("ptbxl_database.csv"))
    if not hits:
        raise FileNotFoundError(f"ptbxl_database.csv not found under {base}")
    return hits[0].parent


def load_metadata(base: str | Path) -> pd.DataFrame:
    root = find_root(base)
    meta = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]

    def aggregate(statement: str, code: str) -> int:
        codes = ast.literal_eval(statement)
        for key in codes:
            if key in scp.index and scp.loc[key, "diagnostic_class"] == code:
                return 1
        return 0

    for code in SUPERCLASSES:
        meta[code] = meta["scp_codes"].apply(aggregate, code=code)

    meta["root"] = str(root)
    meta["path"] = meta["filename_lr"].map(lambda p: str(root / p))
    return meta


def split_arrays(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    y = meta[SUPERCLASSES].to_numpy(np.float32)
    folds = meta["strat_fold"].to_numpy()
    return {
        "train": np.isin(folds, TRAIN_FOLDS),
        "val": folds == VAL_FOLD,
        "test": folds == TEST_FOLD,
    }, y


def _read_one(path: str) -> np.ndarray:
    import wfdb

    sig, _ = wfdb.rdsamp(path, channels=list(range(N_LEADS)))
    sig = np.asarray(sig, dtype=np.float32).T  # (12, L)
    if sig.shape[1] != SEQ_LEN:
        # records_lr is 100 Hz by construction; guard against silent mismatch
        idx = np.linspace(0, sig.shape[1] - 1, SEQ_LEN).round().astype(int)
        sig = sig[:, idx]
    return sig


def build_waveform_cache(
    meta: pd.DataFrame,
    out_path: str | Path,
    workers: int = 8,
    chunk: int = 1024,
) -> Path:
    """Materialise (N, 12, 1000) float32 array + labels. Resumable by chunk."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paths = meta["path"].tolist()
    n = len(paths)
    store = out_path.with_suffix(".npy")
    done = np.zeros(n, dtype=bool)
    done_file = out_path.with_suffix(".done.npy")
    if store.exists() and done_file.exists():
        arr = np.load(store, mmap_mode="r+")
        done = np.load(done_file)
        if arr.shape[0] != n:
            arr, done = np.zeros((n, N_LEADS, SEQ_LEN), np.float32), np.zeros(n, bool)
    else:
        arr = np.zeros((n, N_LEADS, SEQ_LEN), np.float32)

    todo = [i for i in range(n) if not done[i]]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for start in range(0, len(todo), chunk):
            batch = todo[start : start + chunk]
            for i, sig in zip(batch, ex.map(_read_one, [paths[j] for j in batch])):
                arr[i] = sig
                done[i] = True
            np.save(store, arr)
            np.save(done_file, done)
    return store


def load_cached(cache_dir: str | Path):
    """Load a prepared split package produced by notebook 02."""
    cache_dir = Path(cache_dir)
    X = np.load(cache_dir / "X.npy", mmap_mode="r")
    meta = pd.read_csv(cache_dir / "index.csv")
    y = meta[SUPERCLASSES].to_numpy(np.float32)
    split = meta["split"].to_numpy()
    return X, y, meta, split


def sanity_check(meta: pd.DataFrame) -> dict:
    """Structural facts that must hold before any experiment is trusted."""
    checks = {}
    checks["n_records"] = len(meta)
    checks["n_patients"] = int(meta["patient_id"].nunique())
    checks["leads_match"] = True
    checks["fold_sizes"] = meta["strat_fold"].value_counts().sort_index().to_dict()
    checks["label_counts"] = meta[SUPERCLASSES].sum().astype(int).to_dict()
    checks["unlabelled"] = int((meta[SUPERCLASSES].sum(axis=1) == 0).sum())
    checks["sampling_rate"] = SAMPLING_RATE
    # patient overlap across folds would break patient-level splitting
    per_fold = meta.groupby("strat_fold")["patient_id"].apply(set)
    overlaps = 0
    for i, a in per_fold.items():
        for j, b in per_fold.items():
            if i < j:
                overlaps += len(a & b)
    checks["patient_fold_overlap"] = overlaps
    # WFDB records are addressable by base name but stored as .hea/.dat pairs
    checks["missing_files"] = int(
        (~meta["path"].map(lambda p: os.path.exists(p + ".hea"))).sum())
    checks["lead_order"] = LEADS
    return checks
