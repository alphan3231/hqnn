#!/usr/bin/env python3
"""Patient-level paired statistics for the saved test predictions.

Records from one patient share acquisition conditions; resampling records treats
them as independent. This script recomputes the headline intervals with the
patient as the resampling unit and writes them next to the record-level ones, so
the two can be compared directly.

    python tools/patient_stats.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lahqnn.metrics import (bootstrap_ci, evaluate, paired_patient_bootstrap,  # noqa: E402
                           patient_bootstrap_ci)

MERGED = ROOT / "artifacts" / "merged"
OUT = ROOT / "reports" / "latest" / "patient_stats.json"

PAIRS = [
    ("quantum_q6_d2_ring", "classical_q6", "v1 frozen: quantum vs classical readout"),
    ("joint_quantum_q6_d2_ring", "joint_classical_q6", "v1 joint: quantum vs classical"),
    ("quantum_one_lead", "classical_one_lead", "v1 missing leads: single lead"),
    ("quantum_all", "classical_all", "v1 missing leads: all twelve"),
    ("quantum", "classical_relational", "v2: quantum vs relational control"),
    ("quantum", "classical_flat", "v2: quantum vs flat control"),
]


def load_pred(stem: str):
    for base in (MERGED, ROOT / "artifacts" / "runs"):
        for f in base.rglob(f"pred_{stem}.npz") if base.name == "runs" else [base / f"pred_{stem}.npz"]:
            if f.exists():
                d = np.load(f)
                return d["y"], d["prob"]
    return None


def patients_for_test() -> np.ndarray | None:
    p = MERGED / "lead_tokens.npz"
    if not p.exists():
        return None
    d = np.load(p)
    split = d["split"]
    return d["patient_id"][split == 2]


def main():
    patients = patients_for_test()
    if patients is None:
        raise SystemExit("lead_tokens.npz (with patient ids) is required; "
                         "promote it from stage 15 first")

    report = {"n_test_records": int(len(patients)),
              "n_test_patients": int(len(np.unique(patients))), "comparisons": []}

    for a_stem, b_stem, label in PAIRS:
        pa, pb = load_pred(a_stem), load_pred(b_stem)
        if pa is None or pb is None:
            report["comparisons"].append({"comparison": label, "status": "missing",
                                          "a": a_stem, "b": b_stem})
            continue
        ya, pra = pa
        yb, prb = pb
        if len(ya) != len(patients) or len(yb) != len(patients):
            report["comparisons"].append({"comparison": label,
                                          "status": f"length mismatch {len(ya)}/{len(yb)}"
                                                    f" vs {len(patients)}"})
            continue
        rec_lo, rec_hi = bootstrap_ci(ya, pra, n_boot=1000)
        pat_a = patient_bootstrap_ci(ya, pra, patients, n_boot=1000)
        pat_b = patient_bootstrap_ci(yb, prb, patients, n_boot=1000)
        paired = paired_patient_bootstrap((ya, pra), (yb, prb), patients, n_boot=1000)
        report["comparisons"].append({
            "comparison": label,
            "a": a_stem, "b": b_stem,
            "auc_a": float(evaluate(ya, pra)["macro_auc"]),
            "auc_b": float(evaluate(yb, prb)["macro_auc"]),
            "record_ci_a": [rec_lo, rec_hi],
            "patient_ci_a": pat_a["ci"],
            "patient_ci_b": pat_b["ci"],
            "delta_patient": paired["delta"],
            "delta_ci_patient": paired["ci"],
            "p_two_sided_patient": paired["p_two_sided"],
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {OUT}")
    for c in report["comparisons"]:
        if "delta_patient" in c:
            print(f"  {c['comparison']:48s} Δ={c['delta_patient']:+.4f} "
                  f"[{c['delta_ci_patient'][0]:+.4f}, {c['delta_ci_patient'][1]:+.4f}] "
                  f"p={c['p_two_sided_patient']:.3f}")


if __name__ == "__main__":
    main()
