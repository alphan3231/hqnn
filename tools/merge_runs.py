#!/usr/bin/env python3
"""Merge per-stage Kaggle outputs into one flat directory for local analysis.

Stages that were split across notebooks (e.g. the scaling study runs as 07, 07b
and 07c) all write `scaling.json`; those documents are deep-merged key-wise so no
part of the grid is lost. Everything else is linked from its latest producer.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts" / "runs"
MERGED = ROOT / "artifacts" / "merged"
SKIP = {".log", ".npy", ".csv", ".pt"}
DEEP_MERGE = {"scaling.json", "quantum_training.json", "v2_joint.json"}


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def main():
    if MERGED.exists():
        shutil.rmtree(MERGED)
    MERGED.mkdir(parents=True)
    counts, merged_json = {}, set()
    for stage in sorted(RUNS.glob("lahqnn-*")):
        for f in stage.iterdir():
            if not f.is_file() or f.suffix in SKIP:
                continue
            dst = MERGED / f.name
            if f.name in DEEP_MERGE:
                old = json.loads(dst.read_text()) if dst.exists() else {}
                dst.write_text(json.dumps(deep_merge(old, json.loads(f.read_text())),
                                          indent=2, default=str))
                merged_json.add(f.name)
                continue
            if dst.exists() and dst.stat().st_mtime >= f.stat().st_mtime:
                continue
            if dst.exists():
                dst.unlink()
            os.symlink(f.resolve(), dst)
            counts[f.suffix or "other"] = counts.get(f.suffix or "other", 0) + 1
    print(f"merged into {MERGED}: {counts}")
    if merged_json:
        print(f"deep-merged: {sorted(merged_json)}")


if __name__ == "__main__":
    main()
