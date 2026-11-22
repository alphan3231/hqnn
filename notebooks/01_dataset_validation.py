"""LA-HQNN stage 01 — validate the attached PTB-XL mirror before any science.

Checks structure, metadata integrity, lead ordering, waveform fidelity, official
folds and patient disjointness. Fails loudly rather than silently proceeding.
"""
import json
import sys
import traceback
from pathlib import Path

import numpy as np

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
        return str(local)  # local development / analysis run
    raise SystemExit("lahqnn-code dataset is not mounted at a known path")


sys.path.insert(0, _code_root())
from lahqnn import LEADS, SUPERCLASSES
from lahqnn.data import load_metadata, find_root, sanity_check

from lahqnn.harness import data_root, ensure_deps
WORK = Path("/kaggle/working")
REPORT = {}
FAIL = []


def check(name, ok, detail=None):
    REPORT[name] = {"pass": bool(ok), "detail": detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail if detail is not None else ''}",
          flush=True)
    if not ok:
        FAIL.append(name)


def main():
    ensure_deps(("wfdb",))
    root = data_root()
    REPORT["root"] = str(root)
    entries = sorted(p.name for p in root.iterdir())
    REPORT["root_entries"] = entries

    check("ptbxl_database.csv", (root / "ptbxl_database.csv").exists())
    check("scp_statements.csv", (root / "scp_statements.csv").exists())
    check("records100", (root / "records100").is_dir())
    check("records500", (root / "records500").is_dir())
    if FAIL:
        return

    meta = load_metadata(root)
    meta["root"] = str(root)
    meta["path"] = meta["filename_lr"].map(lambda p: str(root / p))
    print(meta.shape)

    checks = sanity_check(meta)
    REPORT["structure"] = checks
    # Official release sizes: v1.0.3 -> 21799 records / 18869 patients,
    # v1.0.1 -> 21837 / 18885. Anything else means the mirror was modified.
    KNOWN = {21799: 18869, 21837: 18885}
    check("record count matches an official release",
          checks["n_records"] in KNOWN, checks["n_records"])
    check("patient count matches that release",
          KNOWN.get(checks["n_records"]) == checks["n_patients"],
          checks["n_patients"])
    check("patient-fold overlap == 0", checks["patient_fold_overlap"] == 0,
          checks["patient_fold_overlap"])
    sample_paths = meta["path"].head(3).tolist()
    REPORT["sample_paths"] = sample_paths
    REPORT["sample_exists"] = [__import__("os").path.exists(q + ".hea")
                               for q in sample_paths]
    check("all waveform files present", checks["missing_files"] == 0,
          checks["missing_files"])
    # Records carrying only rhythm/form statements have no diagnostic superclass.
    # They are excluded from the superclass task by construction (standard practice).
    check("unlabelled records are a small minority",
          checks["unlabelled"] < 0.05 * len(meta), checks["unlabelled"])
    check("10 official folds", len(checks["fold_sizes"]) == 10, checks["fold_sizes"])
    check("sampling rate 100 Hz", checks["sampling_rate"] == 100)

    # ---- waveform-level checks on a stratified sample
    import wfdb

    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(meta), size=64, replace=False)
    shapes, nan_counts, zero_leads, names_seen, amp = [], 0, 0, set(), []
    for i in sample_idx:
        rec = wfdb.rdrecord(meta["path"].iloc[i])
        sig = np.asarray(rec.p_signal)
        shapes.append(tuple(sig.shape))
        nan_counts += int(np.isnan(sig).sum())
        zero_leads += int((np.abs(sig).max(axis=0) < 1e-9).sum())
        names_seen.add(tuple(rec.sig_name))
        amp.append(float(np.abs(sig).max()))

    check("sample shape (1000,12)", set(shapes) == {(1000, 12)}, sorted(set(shapes)))
    # PTB-XL headers capitalise 'aVR' as 'AVR'; compare case-insensitively
    check("lead order == I,II,III,aVR,aVL,aVF,V1..V6",
          all(tuple(x.upper() for x in n) == tuple(l.upper() for l in LEADS)
              for n in names_seen),
          [list(n) for n in names_seen][:1])
    check("no NaNs in sample", nan_counts == 0, nan_counts)
    check("no dead leads in sample", zero_leads == 0, zero_leads)
    check("physiological amplitude (mV)", max(amp) < 20 and min(amp) > 0.01,
          [round(min(amp), 3), round(max(amp), 3)])

    # ---- duplicate detection (ecg_id unique, filename unique)
    check("unique ecg_id", meta.index.is_unique)
    check("unique filenames", meta["filename_lr"].is_unique)

    # ---- label prevalence for the 5 superclasses
    prev = {c: round(float(meta[c].mean()), 4) for c in SUPERCLASSES}
    REPORT["prevalence"] = prev
    check("all superclasses populated", all(v > 0.01 for v in prev.values()), prev)

    # ---- fold sizes within a sane range (official split is near-balanced)
    sizes = np.array(list(checks["fold_sizes"].values()))
    check("fold sizes 1800-2600", bool((sizes > 1800).all() and (sizes < 2600).all()),
          sizes.tolist())

    # ---- dataset version + integrity
    import hashlib
    import re

    import pandas as pd

    sums_file = root / "SHA256SUMS.txt"
    sha_ok, sha_checked = None, 0
    if sums_file.exists():
        sums = pd.read_csv(sums_file, sep=r"\s+", header=None, names=["sha", "path"])
        rng2 = np.random.default_rng(1)
        pick = rng2.choice(len(sums), size=min(200, len(sums)), replace=False)
        bad = 0
        for i in pick:
            rel = str(sums.iloc[i]["path"]).removeprefix("./")
            f = root / rel
            if not f.exists():
                bad += 1
                continue
            bad += int(hashlib.sha256(f.read_bytes()).hexdigest() != sums.iloc[i]["sha"])
            sha_checked += 1
        sha_ok = bad == 0
    m = re.search(r"(\d+\.\d+\.\d+)", str(root))
    version = m.group(1) if m else "unknown"
    REPORT["dataset_version"] = version
    REPORT["sha256sums_entries"] = int(len(sums)) if sums_file.exists() else 0
    check("version detected (1.0.x)", version.startswith("1.0."), version)
    if sha_checked:
        check("sample checksums match SHA256SUMS", sha_ok, f"{sha_checked} files")
    check("LICENSE present", (root / "LICENSE.txt").exists())

    REPORT["license"] = "ODC-By (PTB-XL " + str(version) + ")"
    REPORT["dataset_ref"] = "garethwmch/ptb-xl-1-0-3"
    REPORT["leads"] = LEADS
    REPORT["superclasses"] = SUPERCLASSES
    REPORT["split"] = {"train_folds": [1, 2, 3, 4, 5, 6, 7, 8],
                       "val_fold": 9, "test_fold": 10}
    REPORT["duplicate_patients"] = int(
        meta["patient_id"].duplicated().sum())


if __name__ == "__main__":
    try:
        main()
    except Exception:
        REPORT["fatal"] = traceback.format_exc()
        print(REPORT["fatal"], flush=True)
        FAIL.append("fatal")
    REPORT["all_passed"] = not FAIL
    REPORT["failed_checks"] = FAIL
    Path("/kaggle/working/validation.json").write_text(json.dumps(REPORT, indent=2))
    print(json.dumps({"all_passed": REPORT["all_passed"], "failed": FAIL}))
    if FAIL:
        sys.exit(1)
