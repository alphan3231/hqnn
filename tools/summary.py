#!/usr/bin/env python3
"""Local snapshot of everything measured so far, straight from artifacts/."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts" / "runs"


def load(stage, name):
    p = RUNS / f"lahqnn-{stage}" / name
    return json.loads(p.read_text()) if p.exists() else None


def auc(entry):
    if not entry:
        return None
    s = entry.get("macro_auc_test", entry)
    if isinstance(s, dict) and "macro_auc" in s:
        s = s["macro_auc"]
    return (s["mean"], s["std"], s.get("n")) if isinstance(s, dict) and "mean" in s else None


def line(label, v, width=34):
    if v is None:
        print(f"{label:<{width}} —")
    else:
        print(f"{label:<{width}} {v[0]:.4f} +/- {v[1]:.4f}  (n={v[2]})")


def main():
    print("== classical deep baselines ==")
    d = load("03", "baselines.json")
    if d:
        for k, v in d["results"].items():
            line(k, auc(v))
    else:
        print("not run")

    print("\n== feature baselines ==")
    d = load("04", "feature_baselines.json")
    if d:
        for k, v in d["results"].items():
            line(k, auc(v))
    else:
        print("not run")

    print("\n== LA-HQNN frozen readouts ==")
    d = load("06", "quantum_training.json")
    if d:
        bm = d.get("backbone_metrics", {})
        if "test" in bm:
            print(f"backbone (classical head)           {bm['test']['macro_auc']:.4f}")
        for k, v in d["results"].items():
            line(k, auc(v))
    else:
        print("not run")

    print("\n== joint training ==")
    d = load("06b", "joint_training.json")
    if d:
        for k, v in d["results"].items():
            line(k, auc(v))
        if d.get("pending"):
            print("pending:", d["pending"])
    else:
        print("not run")

    for stage, name, title in (
        ("07", "scaling.json", "qubit/depth scaling"),
        ("08", "data_efficiency.json", "data efficiency"),
        ("09", "missing_leads.json", "missing leads"),
        ("10", "ecg_noise.json", "ECG noise"),
        ("11", "quantum_noise.json", "quantum noise"),
        ("12", "ablation.json", "ablations"),
    ):
        print(f"\n== {title} ==")
        d = load(stage, name)
        print("complete" if d else "not run")
        if d and stage == "09":
            for cond, v in d["results"].items():
                for head, res in v["heads"].items():
                    a = auc(res)
                    if a:
                        print(f"  {cond:16s} {head:10s} {a[0]:.4f}")
        if d and stage == "10":
            for cond, v in d["results"].items():
                for head, res in v["heads"].items():
                    a = auc(res)
                    if a:
                        print(f"  {cond:24s} {head:10s} {a[0]:.4f}")


if __name__ == "__main__":
    main()
