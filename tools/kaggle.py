#!/usr/bin/env python3
"""Kaggle orchestration: package code, push jobs, poll, fetch outputs.

Usage
  python tools/kaggle.py code                      # (re)build the private code dataset
  python tools/kaggle.py push 00 --gpu             # push notebooks/00_*.py and run
  python tools/kaggle.py status 00
  python tools/kaggle.py logs 00
  python tools/kaggle.py output 00
  python tools/kaggle.py push 06 --gpu --dataset alphanzcan/lahqnn-artifacts --wait
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "code"
KERNELS = ROOT / "build" / "kernels"
NOTEBOOKS = ROOT / "notebooks"
ARTIFACTS = ROOT / "artifacts"

KAGGLE_BIN = str(ROOT / ".venv" / "bin" / "kaggle") if (ROOT / ".venv" / "bin" / "kaggle").exists() else "kaggle"

# Per-account credential directories. Kaggle's CLI reads KAGGLE_CONFIG_DIR, so
# accounts are isolated without ever moving the active credentials aside.
LEGACY_BIN = "/opt/homebrew/bin/kaggle"  # 2.0.1: authenticates with kaggle.json
CONFIG_DIRS = {
    # account -> credential directory (None = default ~/.kaggle, OAuth token, new CLI)
    "alphanzcan": None,
    "adnanankaral": str(Path.home() / ".kaggle_accounts" / "accountB"),
    "drmkurt": str(Path.home() / ".kaggle_accounts" / "accountC"),
    "ahuaksuozcan": str(Path.home() / ".kaggle_accounts" / "accountD"),
    "mestanozgurozcan": str(Path.home() / ".kaggle_accounts" / "accountE"),
    "alphanozcann": str(Path.home() / ".kaggle_accounts" / "accountF"),
    "ncigencer": str(Path.home() / ".kaggle_accounts" / "accountG"),
}
ACCOUNT = "alphanzcan"
OWNER = ACCOUNT
CODE_DATASET = f"{OWNER}/lahqnn-code"  # noqa: F821 - set by use_account
DATA_DATASET = "garethwmch/ptb-xl-1-0-3"
PYTHON = sys.executable


def _bin() -> str:
    """The default account uses the OAuth-capable CLI; others use the
    kaggle.json-capable legacy CLI, which is the only one that honours a
    per-account credential directory."""
    return KAGGLE_BIN if ACCOUNT == "alphanzcan" else LEGACY_BIN


def _env() -> dict:
    env = os.environ.copy()
    cfg = CONFIG_DIRS.get(ACCOUNT)
    if cfg:
        env["KAGGLE_CONFIG_DIR"] = cfg
    return env


def use_account(name: str) -> None:
    """Switch the Kaggle identity used by every subsequent call."""
    global ACCOUNT, OWNER, CODE_DATASET, ARTIFACT_DATASET
    if name not in CONFIG_DIRS:
        raise SystemExit(f"unknown account {name!r}; known: {sorted(CONFIG_DIRS)}")
    ACCOUNT = OWNER = name
    CODE_DATASET = f"{OWNER}/lahqnn-code"  # noqa: F821 - set by use_account
    ARTIFACT_DATASET = f"{OWNER}/lahqnn-artifacts"  # noqa: F811 - reassigned by use_account


def sh(cmd: list[str], cwd: Path | None = None, check=True):
    proc = subprocess.run(cmd, cwd=cwd, text=True, env=_env())
    if check and proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def capture(cmd: list[str], cwd: Path | None = None) -> str:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True,
                          env=_env()).stdout


# ------------------------------------------------------------------ code dataset
def build_code() -> None:
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir(parents=True)
    shutil.copytree(ROOT / "src" / "lahqnn", BUILD / "lahqnn",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    req = ROOT / "src" / "requirements.txt"
    if req.exists():
        shutil.copy(req, BUILD / "requirements.txt")
    meta = {
        "title": f"LA-HQNN research code {OWNER}",
        "id": CODE_DATASET,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (BUILD / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    kaggle = _bin()
    rc = sh([kaggle, "datasets", "version", "-p", str(BUILD), "-r", "zip", "-m",
             f"code {time.strftime('%Y-%m-%d %H:%M')}"], check=False)
    if rc != 0:
        sh([kaggle, "datasets", "create", "-p", str(BUILD), "-r", "zip"])
    wait_dataset_ready(CODE_DATASET)
    print(f"code dataset: {CODE_DATASET}")


# ---------------------------------------------------------------------- kernels
def wait_dataset_ready(ref: str, timeout_s: int = 600) -> None:
    """Kaggle processes dataset versions asynchronously; kernels need a ready mount."""
    kaggle = _bin()
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        out = capture([kaggle, "datasets", "status", ref]).strip()
        if "ready" in out.lower():
            print(f"{ref}: ready")
            return
        time.sleep(10)
    print(f"WARNING: {ref} not reported ready within {timeout_s}s")


def _slug(stage: str) -> str:
    """Kaggle slugifies underscores in kernel titles to hyphens."""
    return f"{OWNER}/lahqnn-{stage}".lower().replace("_", "-")


def _script_for(stage: str) -> Path:
    exact = NOTEBOOKS / f"{stage}.py"
    if exact.exists():
        return exact
    hits = sorted(NOTEBOOKS.glob(f"{stage}_*.py"))
    if not hits:
        raise SystemExit(f"no notebook script matching {stage}.py or {stage}_*.py")
    return hits[0]


def push(stage: str, gpu=False, internet=True, datasets=(), wait=False,
         timeout_h=9.0, machine="nvidiaTeslaT4") -> str:
    script = _script_for(stage)
    title = "LAHQNN " + stage
    slug = f"lahqnn-{stage}".lower().replace("_", "-")
    ref = f"{OWNER}/{slug}"
    out = KERNELS / slug
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    meta = {
        "id": ref,
        "title": title,
        "code_file": script.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": bool(gpu),
        "enable_tpu": False,
        "enable_internet": bool(internet),
        "dataset_sources": sorted({DATA_DATASET, CODE_DATASET, *datasets}),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    if gpu:
        meta["machine_shape"] = machine
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    shutil.copy(script, out / script.name)

    kaggle = _bin()
    res = subprocess.run([kaggle, "kernels", "push", "-p", str(out)],
                         text=True, capture_output=True, env=_env())
    combined = (res.stdout or "") + (res.stderr or "")
    if "error" in combined.lower() or res.returncode != 0:
        raise SystemExit(f"push failed for {ref}:\nout: {res.stdout}\nerr: {res.stderr}")
    print(f"pushed {ref}")
    if wait:
        wait_for(ref, timeout_h=timeout_h)
    return ref


def wait_for(ref: str, timeout_h=9.0, interval=60) -> str:
    kaggle = _bin()
    deadline = time.time() + timeout_h * 3600
    while time.time() < deadline:
        status = capture([kaggle, "kernels", "status", ref]).strip()
        print(status)
        low = status.lower()
        if "complete" in low or "success" in low:
            return "complete"
        if "error" in low or "failed" in low or "cancel" in low:
            return "failed"
        time.sleep(interval)
    return "timeout"


def status(stage: str):
    print(capture([_bin(), "kernels", "status", _slug(stage)]))


def logs(stage: str, tail=200):
    ref = _slug(stage)
    kaggle = _bin()
    dst = ARTIFACTS / "logs" / f"lahqnn-{stage}"
    dst.mkdir(parents=True, exist_ok=True)
    sh([kaggle, "kernels", "output", ref, "-p", str(dst)], check=False)
    for f in sorted(dst.glob("*.log")):
        lines = f.read_text(errors="replace").splitlines()
        print(f"== {f.name} (last {tail}) ==")
        print("\n".join(lines[-tail:]))


def output(stage: str):
    ref = _slug(stage)
    dst = ARTIFACTS / "runs" / f"lahqnn-{stage}"
    dst.mkdir(parents=True, exist_ok=True)
    sh([_bin(), "kernels", "output", ref, "-p", str(dst)])
    print(f"synced to {dst}")


ARTIFACT_DATASET = f"{OWNER}/lahqnn-artifacts"  # noqa: F811 - reassigned by use_account


def promote(stage: str, files=None, message=None):
    """Promote selected run outputs to the shared private artifact dataset."""
    src = ARTIFACTS / "runs" / f"lahqnn-{stage}"
    if not src.exists():
        raise SystemExit(f"no synced outputs for {stage}; run `output {stage}` first")
    build = ROOT / "build" / "artifacts"
    build.mkdir(parents=True, exist_ok=True)
    wanted = set(files or [])
    copy_all = not wanted
    copied = []
    SKIP = ("X.npy", "index.csv", "backbone.pt")
    for f in src.rglob("*"):
        if not f.is_file() or f.name.endswith(".log"):
            continue
        if f.name in SKIP or "cache" in f.parts or f.stat().st_size > 60_000_000:
            continue
        if not copy_all and f.name not in wanted and f.stem not in wanted:
            continue
        shutil.copy(f, build / f.name)
        copied.append(f.name)
    if not copied:
        raise SystemExit("nothing to promote")
    meta_path = build / "dataset-metadata.json"
    meta_path.write_text(json.dumps(
        {"title": f"LA-HQNN artifacts {OWNER}", "id": ARTIFACT_DATASET,
         "licenses": [{"name": "CC0-1.0"}]}, indent=2))
    kaggle = _bin()
    rc = sh([kaggle, "datasets", "version", "-p", str(build), "-r", "zip", "-m",
             message or f"from {stage}"], check=False)
    if rc != 0:
        sh([kaggle, "datasets", "create", "-p", str(build), "-r", "zip"])
    wait_dataset_ready(ARTIFACT_DATASET)
    print(f"promoted {len(copied)} files -> {ARTIFACT_DATASET}: {copied}")


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return
    cmd, rest = argv[1], argv[2:]
    if "--account" in rest:
        i = rest.index("--account")
        use_account(rest[i + 1])
        del rest[i:i + 2]
    if cmd == "code":
        build_code()
    elif cmd == "push":
        stage = rest[0].lstrip("-")
        gpu = "--gpu" in rest
        no_internet = "--no-internet" in rest
        wait = "--wait" in rest
        ds = [rest[i + 1] for i, a in enumerate(rest) if a == "--dataset"]
        push(stage, gpu=gpu, internet=not no_internet, datasets=ds, wait=wait)
    elif cmd in {"status", "logs", "output"}:
        {"status": status, "logs": logs, "output": output}[cmd](rest[0].lstrip("-"))
    elif cmd == "promote":
        stage = rest[0].lstrip("-")
        files = []
        if "--files" in rest:
            j = rest.index("--files") + 1
            while j < len(rest) and not rest[j].startswith("--"):
                files.append(rest[j]); j += 1
        msg = rest[rest.index("--message") + 1] if "--message" in rest else None
        promote(stage, files, msg)
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv)
