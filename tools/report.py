#!/usr/bin/env python3
"""Write reports/latest/RESULTS.md from the measured artifacts.

Every number comes from a JSON produced by a Kaggle stage; nothing is typed by
hand, so the report cannot drift from the runs.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MERGED = ROOT / "artifacts" / "merged"
OUT = ROOT / "reports" / "latest" / "RESULTS.md"


def load(name):
    p = MERGED / name
    return json.loads(p.read_text()) if p.exists() else None


def auc(entry):
    if not entry:
        return (None, None, 0)
    s = entry.get("macro_auc_test", entry)
    if isinstance(s, dict) and isinstance(s.get("macro_auc"), dict):
        s = s["macro_auc"]
    if isinstance(s, dict) and "mean" in s:
        return (s["mean"], s["std"], s.get("n", 0))
    return (None, None, 0)


def row(name, m, s, n):
    return f"| {name} | {m:.4f} ± {s:.4f} | {n} |" if m is not None else f"| {name} | — | — |"


def main():
    stats = load("statistics.json") or {}
    lines = ["# LA-HQNN — measured results", "",
             "PTB-XL v1.0.3 (21,799 records / 18,869 patients), official patient-stratified "
             "folds: train 1–8, validation 9, test 10. Metric: macro AUC on the test fold.",
             "All values are mean ± s.d. across seeds; every number is generated from the "
             "stage artifacts by `tools/report.py`.", ""]

    bl = load("baselines.json")
    if bl:
        lines += ["## Classical deep baselines (12-channel, 5 seeds)", "",
                  "| model | macro AUC | seeds |", "|---|---|---|"]
        for k, v in bl["results"].items():
            lines.append(row(k, *auc(v)))
        lines.append("")

    fb = load("feature_baselines.json")
    if fb:
        lines += ["## Handcrafted-feature baselines (252 features, 5 seeds)", "",
                  "| model | macro AUC | seeds |", "|---|---|---|"]
        for k, v in fb["results"].items():
            lines.append(row(k, *auc(v)))
        lines.append("")

    qt = load("quantum_training.json")
    if qt:
        lines += ["## Frozen lead-aware backbone: quantum vs classical readout (5 seeds)", "",
                  "| readout | macro AUC | seeds |", "|---|---|---|"]
        for k, v in sorted(qt["results"].items()):
            lines.append(row(k, *auc(v)))
        bm = qt.get("backbone_metrics", {}).get("test", {})
        if "macro_auc" in bm:
            lines.append(f"\nBackbone (classical readout, seed 0): **{bm['macro_auc']:.4f}**.")
        lines.append("")

    jt = load("joint_training.json")
    if jt:
        lines += ["## Joint end-to-end training (5 seeds)", "",
                  "| head | macro AUC | seeds |", "|---|---|---|"]
        for k, v in sorted(jt["results"].items()):
            lines.append(row(k, *auc(v)))
        lines.append("")

    sc = load("scaling.json")
    if sc:
        lines += ["## Qubit scaling (depth 2, ring entanglement)", "",
                  "| qubits | quantum | classical control |", "|---|---|---|"]
        ctrl = {v["config"]["n_qubits"]: auc(v) for v in sc.get("classical_controls", {}).values()}
        rows = {}
        for v in sc["quantum"].values():
            c = v["config"]
            if c["topo"] == "ring" and c["depth"] == 2:
                rows[c["n_qubits"]] = auc(v)
        for nq in sorted(rows):
            q = rows[nq]; k = ctrl.get(nq, (None, None, 0))
            lines.append(f"| {nq} | {q[0]:.4f} ± {q[1]:.4f} | "
                         + (f"{k[0]:.4f} ± {k[1]:.4f}" if k[0] else "—") + " |")
        lines.append("")

    for name, title in (("data_efficiency.json", "Data efficiency"),
                        ("missing_leads.json", "Missing-lead robustness"),
                        ("ecg_noise.json", "ECG signal noise"),
                        ("quantum_noise.json", "Quantum noise and finite shots"),
                        ("ablation.json", "Ablation: encoder × lead-graph topology")):
        d = load(name)
        if not d:
            continue
        lines += [f"## {title}", ""]
        src = d.get("results", d.get("variants", d))
        if name == "data_efficiency.json":
            lines += ["| fraction | n_train | quantum | classical |", "|---|---|---|---|"]
            for frac, v in sorted(src.items(), key=lambda kv: float(kv[0])):
                q = next((auc(x) for k, x in v["heads"].items() if k.startswith("quantum")),
                         (None, None, 0))
                c = next((auc(x) for k, x in v["heads"].items() if k.startswith("classical")),
                         (None, None, 0))
                lines.append(f"| {frac} | {v['n_train']} | {q[0]:.4f} | {c[0]:.4f} |")
            lines.append("")
            continue
        if name == "quantum_noise.json":
            dep = src.get("depolarising", {})
            lines += ["| condition | macro AUC | seeds |", "|---|---|---|"]
            for k, v in sorted(dep.items()):
                m = auc(v)
                lines.append(f"| trained under {k} | {m[0]:.4f} ± {m[1]:.4f} | {m[2]} |")
            fs = src.get("finite_shots", {})
            for k, v in sorted(fs.items()):
                m = auc(v)
                lines.append(f"| inference {k} | {m[0]:.4f} ± {m[1]:.4f} | {m[2]} |")
            lines.append("")
            continue
        lines += ["| condition | quantum | classical |", "|---|---|---|"]
        for key, v in src.items():
            heads = v.get("heads") if isinstance(v, dict) else None
            if not heads:
                continue
            cells = []
            for head in ("quantum", "classical"):
                m = next((auc(x) for k, x in heads.items() if k.startswith(head)), (None, None, 0))
                cells.append(f"{m[0]:.4f}" if m[0] else "—")
            lines.append(f"| {key} | {cells[0]} | {cells[1]} |")
        lines.append("")

    if stats.get("paired_record_bootstrap"):
        lines += ["## Paired record-level comparisons (bootstrap over test records)", "",
                  "| comparison | Δ AUC | 95% CI | p |", "|---|---|---|---|"]
        for p in stats["paired_record_bootstrap"]:
            lines.append(f"| {p['comparison']} | {p['delta']:+.4f} | "
                         f"[{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] | {p['p_two_sided']:.3g} |")
        lines.append("")

    bench = load("quantum_benchmark.json")
    if bench and isinstance(bench.get("gradient_variance"), dict):
        gv = {k: v["log10_grad_var"] for k, v in bench["gradient_variance"].items()
              if "log10_grad_var" in v}
        if gv:
            worst = min(gv.items(), key=lambda kv: kv[1])
            lines += ["## Barren plateaus", "",
                      f"{len(gv)} (qubit, depth, topology) configurations measured at "
                      f"initialisation. Lowest gradient variance: `{worst[0]}` at "
                      f"log10 var = {worst[1]:.2f}.", ""]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
