"""Job harness shared by every Kaggle stage: data preparation and IO."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import SUPERCLASSES
from .data import find_root
from .preprocess import clean

# Waveform cache lives outside /kaggle/working: it is ~500 MB and must never be
# shipped as kernel output when a stage finishes.
CACHE = Path("/tmp/lahqnn-cache" if Path("/tmp").is_dir() else "/kaggle/working/cache")
INPUT_CANDIDATES = [
    Path("/kaggle/input/ptb-xl-1-0-3"),
    Path("/kaggle/input/ptb-xl-dataset"),
    Path("/kaggle/input/datasets/khyeh0719/ptb-xl-dataset"),
    Path("/kaggle/input/ptb-xl-1-0-3"),
    Path("/kaggle/input/datasets/garethwmch/ptb-xl-1-0-3"),
    Path("/kaggle/input/ptbxl-electrocardiography-database"),
    Path("/kaggle/input/datasets/physionet/ptbxl-electrocardiography-database"),
]

ARTIFACT_CANDIDATES = [
    Path("/kaggle/input/lahqnn-artifacts"),
    Path("/kaggle/input/datasets/alphanzcan/lahqnn-artifacts"),
]


def ensure_deps(pkgs=("wfdb",), quiet=True):
    """Install runtime deps that the Kaggle image does not ship."""
    import importlib
    import subprocess
    import sys

    missing = []
    for name in pkgs:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if not missing:
        return True
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
           "--only-binary=:all:", *missing]
    if not quiet:
        print(" ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        print("dependency install failed:", r.stderr[-500:], flush=True)
        return False
    return True


def artifacts_root() -> Path:
    """Shared artifact dataset mount, for any Kaggle input layout or owner."""
    for cand in ARTIFACT_CANDIDATES:
        if cand.exists():
            return cand
    for base in (Path("/kaggle/input"), Path("/kaggle/input/datasets")):
        if not base.is_dir():
            continue
        for p in base.glob("*"):
            if p.name == "lahqnn-artifacts":
                return p
            if base.name == "datasets" and p.is_dir():
                for q in p.glob("*"):
                    if q.name == "lahqnn-artifacts":
                        return q
    return ARTIFACT_CANDIDATES[0]


def data_root() -> Path:
    """Locate the directory that actually holds ptbxl_database.csv."""
    for cand in INPUT_CANDIDATES:
        if cand.exists():
            try:
                return find_root(cand)
            except FileNotFoundError:
                continue
    hits = sorted(Path("/kaggle/input").rglob("ptbxl_database.csv"))
    if hits:
        return hits[0].parent
    raise FileNotFoundError(
        "No attached dataset contains ptbxl_database.csv; a waveforms-only "
        "PTB-XL mirror cannot support the official folds"
    )


def _read_clean(args) -> np.ndarray:
    import wfdb  # requires ensure_deps("wfdb") in the parent process

    path, mode = args
    sig, _ = wfdb.rdsamp(path)
    return clean(np.asarray(sig, dtype=np.float32).T, mode=mode).astype(np.float16)


def prepare(workers: int | None = None, limit: int | None = None, verbose=True,
            mode: str = "lead"):
    """Return (X float16 memmap, y, meta index, split labels). Cached per session."""
    ensure_deps(("wfdb",))
    CACHE.mkdir(parents=True, exist_ok=True)
    tag = "" if mode == "lead" else f"_{mode}"
    x_path, idx_path = CACHE / f"X{tag}.npy", CACHE / f"index{tag}.csv"
    root = data_root()
    if limit:
        x_path = CACHE / f"X{tag}_{limit}.npy"
        idx_path = CACHE / f"index{tag}_{limit}.csv"
    if x_path.exists() and idx_path.exists():
        if verbose:
            print(f"cache hit: {x_path}", flush=True)
        meta = pd.read_csv(idx_path, index_col="ecg_id")
        return np.load(x_path, mmap_mode="r"), meta[SUPERCLASSES].to_numpy(np.float32), meta

    from .data import load_metadata

    meta = load_metadata(root)
    meta["root"] = str(root)
    meta["path"] = meta["filename_lr"].map(lambda p: str(root / p))
    # Records with only rhythm/form statements have no diagnostic superclass and
    # cannot contribute to a multi-label superclass task (407 of 21837 in v1.0.1).
    labelled = meta[SUPERCLASSES].sum(axis=1) > 0
    n_dropped = int((~labelled).sum())
    meta = meta[labelled]
    if verbose and n_dropped:
        print(f"dropped {n_dropped} records without a diagnostic superclass; "
              f"{len(meta)} remain", flush=True)
    if limit:
        meta = meta.sort_values("strat_fold").groupby("strat_fold").head(
            max(1, limit // 10)).reset_index()
    paths = meta["path"].tolist()
    n = len(paths)
    X = np.zeros((n, 12, 1000), dtype=np.float16)
    workers = workers or min(8, os.cpu_count() or 4)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        jobs = [(p, mode) for p in paths]
        for i, row in enumerate(ex.map(_read_clean, jobs, chunksize=64)):
            X[i] = row
            if verbose and i % 2000 == 0 and i:
                print(f"  {i}/{n} ({time.time()-t0:.0f}s)", flush=True)
    np.save(x_path, X)
    meta.to_csv(idx_path)
    if verbose:
        print(f"prepared {n} records in {time.time()-t0:.0f}s -> {x_path}", flush=True)
    return np.load(x_path, mmap_mode="r"), meta[SUPERCLASSES].to_numpy(np.float32), meta


def split_indices(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    from . import TEST_FOLD, TRAIN_FOLDS, VAL_FOLD

    folds = meta["strat_fold"].to_numpy()
    return {
        "train": np.where(np.isin(folds, TRAIN_FOLDS))[0],
        "val": np.where(folds == VAL_FOLD)[0],
        "test": np.where(folds == TEST_FOLD)[0],
    }


def take(X, idx, dtype=np.float32) -> np.ndarray:
    return np.asarray(X[np.sort(idx)], dtype=dtype)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path


def gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"
