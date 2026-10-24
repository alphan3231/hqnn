"""Experiment identity: stable config hashing for the experiment registry."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone


def canonical(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(canonical(cfg).encode()).hexdigest()[:16]


def experiment_id(stage: str, cfg: dict) -> str:
    return f"{stage}-{config_hash(cfg)}"


def environment() -> dict:
    import sys

    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("torch", "pennylane", "qiskit", "numpy", "scipy", "sklearn", "wfdb", "pandas"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            env[mod] = None
    try:
        import torch

        env["cuda"] = torch.cuda.is_available()
        env["gpu"] = torch.cuda.get_device_name(0) if env["cuda"] else None
    except Exception:
        pass
    return env


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
