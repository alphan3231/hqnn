"""Feature/checkpoint manifests so incompatible caches cannot be mixed."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def sha256_file(path: str | Path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while blk := f.read(chunk):
            h.update(blk)
    return h.hexdigest()


def make_manifest(**fields) -> dict:
    required = ["dataset_version", "split", "seed", "feature_dim", "preprocessing"]
    missing = [k for k in required if k not in fields]
    if missing:
        raise ValueError(f"manifest missing required fields: {missing}")
    fields["created"] = fields.get("created") or __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc
    ).isoformat(timespec="seconds")
    return fields


def write_manifest(path, manifest: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return path


def manifest_matches(path, expected: dict) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    have = json.loads(path.read_text())
    return all(have.get(k) == v for k, v in expected.items())


def save_npz(path, **arrays):
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def load_manifest(path) -> dict:
    return json.loads(Path(path).read_text())
