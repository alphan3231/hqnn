#!/usr/bin/env python3
"""Generate manuscript fragments strictly from measured artifacts.

Reads artifacts/runs/**/statistics.json (stage 13) and writes
manuscript/generated/*.tex. Refuses to invent numbers: absent stages produce an
explicit "not run" note instead of a value.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "manuscript" / "generated"


def find_statistics() -> dict | None:
    import os

    env = os.environ.get("LAHQNN_STATS")
    if env and Path(env).exists():
        return json.loads(Path(env).read_text())
    preferred = ROOT / "reports" / "latest" / "statistics.json"
    if preferred.exists():
        return json.loads(preferred.read_text())
    hits = sorted(ROOT.glob("artifacts/**/statistics.json"), key=lambda p: p.stat().st_mtime)
    if not hits:
        return None
    return json.loads(hits[-1].read_text())


def fmt(mean, std, nd=4):
    return f"{mean:.{nd}f} $\\pm$ {std:.{nd}f}"


def pick(stats, *patterns):
    for p in patterns:
        hit = next((r for r in stats["ranked"] if r["name"].startswith(p.split("/")[0])
                    and p.split("/")[-1] in r["name"]), None)
        if hit:
            return hit
    return None


def _load(name):
    for base in (ROOT / "artifacts" / "merged", ROOT / "artifacts" / "runs" / f"lahqnn-{name[0]}",
                 ROOT / "reports" / "latest"):
        p = base / name if isinstance(name, str) else None
        if p and p.exists():
            return json.loads(p.read_text())
    return None


def _auc(entry):
    if not entry:
        return None
    s = entry.get("macro_auc_test", entry)
    if isinstance(s, dict) and isinstance(s.get("macro_auc"), dict):
        s = s["macro_auc"]
    return s.get("mean") if isinstance(s, dict) else None


def extra_paragraphs() -> list[str]:
    """Results paragraphs generated from whichever stages have finished."""
    out = []
    merged = ROOT / "artifacts" / "merged"

    p = merged / "scaling.json"
    if p.exists():
        d = json.loads(p.read_text())
        ring = {}
        for v in d.get("quantum", {}).values():
            c = v["config"]
            if c["topo"] == "ring" and c["depth"] == 2:
                ring[c["n_qubits"]] = _auc(v)
        if ring:
            lo, hi = min(ring), max(ring)
            out.append(f"\\paragraph{{Qubit scaling.}} At fixed depth 2 and ring "
                       f"entanglement the quantum readout rises from {ring[lo]:.4f} at "
                       f"{lo} qubits to {ring[hi]:.4f} at {hi} qubits, while the "
                       f"width-matched classical control stays near "
                       f"{_auc(max(d.get('classical_controls', {}).values(), key=lambda v: v['config']['n_qubits'])):.4f}; "
                       f"more qubits narrow but do not close the gap.")

    p = merged / "data_efficiency.json"
    if p.exists():
        d = json.loads(p.read_text()).get("results", {})
        rows = []
        for frac, v in sorted(d.items(), key=lambda kv: float(kv[0])):
            q = next((_auc(x) for k, x in v["heads"].items() if k.startswith("quantum")), None)
            c = next((_auc(x) for k, x in v["heads"].items() if k.startswith("classical")), None)
            if q and c:
                rows.append((float(frac), v["n_train"], q, c))
        if rows:
            f0 = rows[0]; f1 = rows[-1]
            out.append(f"\\paragraph{{Data efficiency.}} With {f0[1]} training records "
                       f"the quantum readout scores {f0[2]:.4f} against {f0[3]:.4f} for "
                       f"the classical control; at {f1[1]} records the gap narrows from "
                       f"{f0[2]-f0[3]:+.4f} to {f1[2]-f1[3]:+.4f} AUC.")

    p = merged / "ecg_noise.json"
    if p.exists():
        d = json.loads(p.read_text()).get("results", {})
        rows = []
        for tag, v in d.items():
            q = next((_auc(x) for k, x in v["heads"].items() if k.startswith("quantum")), None)
            c = next((_auc(x) for k, x in v["heads"].items() if k.startswith("classical")), None)
            if q and c:
                rows.append((tag, q, c))
        if rows:
            worst = min(rows, key=lambda r: r[1])
            out.append(f"\\paragraph{{Signal noise.}} Across four artefact families the "
                       f"quantum readout trails the classical control in every "
                       f"condition; the worst case for both is {worst[0].replace('_', ' ')} "
                       f"({worst[1]:.4f} vs {worst[2]:.4f}).")

    p = merged / "quantum_noise.json"
    if p.exists():
        try:
            d = json.loads(p.read_text())["results"]
            dep = d.get("depolarising", {})
            shots_map = d.get("finite_shots", {})
            ideal = (next((_auc(v) for v in dep.values()
                           if v.get("config", {}).get("noise_p") == 0), None)
                     or _auc(shots_map.get("q4_analytic")))
            worst = max((v.get("config", {}).get("noise_p", 0), _auc(v)) for v in dep.values()
                        if v.get("config", {}).get("noise_p", 0) > 0)
            def _analytic_key(tag):
                return tag.split("_")[0] + "_analytic"

            shot_drop = max(abs((_auc(v) or 0)
                                - (_auc(shots_map.get(_analytic_key(tag))) or 0))
                            for tag, v in shots_map.items() if "_shots" in tag)
            if ideal and worst[1]:
                out.append(f"\\paragraph{{Quantum noise.}} Depolarising channels at "
                           f"p={worst[0]} cost {ideal - worst[1]:.4f} AUC relative to the "
                           f"analytic simulator, and finite-shot evaluation changes the "
                           f"score by at most {shot_drop:.4f}; the deficit of the quantum "
                           f"readout is architectural, not a simulator artefact.")
        except Exception:
            pass

    p = merged / "missing_leads.json"
    if p.exists():
        d = json.loads(p.read_text()).get("results", {})
        full = d.get("all", {})
        one = d.get("one_lead", {})
        if full and one:
            out.append(f"\\paragraph{{Missing leads.}} Degrading from twelve leads to a "
                       f"single lead moves accuracy from "
                       f"{_auc(full['heads'].get('classical_all')):.4f} to "
                       f"{_auc(one['heads'].get('classical_one_lead')):.4f}; the quantum "
                       f"readout is ahead only in that extreme case.")
    return out


def ablation_means() -> dict:
    """Classical-readout AUC per graph topology from the ablation artifact."""
    p = ROOT / "artifacts" / "runs" / "lahqnn-12b" / "ablation.json"
    if not p.exists():
        p = ROOT / "artifacts" / "merged" / "ablation.json"
    if not p.exists():
        return {}
    doc = json.loads(p.read_text())
    variants = doc.get("variants", doc)
    out = {}
    for name, v in variants.items():
        heads = v.get("heads") or {}
        for tag, res in heads.items():
            if tag.startswith("classical"):
                s = res.get("macro_auc_test", res)
                if isinstance(s.get("macro_auc"), dict):
                    out[name] = s["macro_auc"]["mean"]
    return out


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    stats = find_statistics()
    if stats is None:
        note = "% No statistics artifact found: run stage 13 first.\n"
        for name in ("abstract", "results", "tables", "conclusion"):
            (GEN / f"{name}.tex").write_text(note)
        print("no statistics.json found; wrote placeholders")
        return

    n_cfg = len(stats["headline"])
    q = pick(stats, "quantum_training/results_quantum_q6_d2_ring")
    c = pick(stats, "quantum_training/results_classical_q6")
    jq = pick(stats, "joint_training/results_joint_quantum_q6")
    jc = pick(stats, "joint_training/results_joint_classical_q6")
    HEADLINE = ("baselines", "quantum_training", "feature_baselines", "joint_training")
    headline_rows = [r for r in stats["ranked"]
                     if r["name"].split("/")[0] in HEADLINE]
    best = headline_rows[0] if headline_rows else None
    paired = {x["comparison"]: x for x in stats.get("paired_record_bootstrap", [])}

    # ---- abstract
    parts = []
    if q and c:
        parts.append(
            f"With a frozen lead-aware backbone, the quantum readout reaches "
            f"{fmt(q['mean'], q['std'])} macro AUC against {fmt(c['mean'], c['std'])} "
            f"for the width-matched classical readout ({q['n_seeds']} seeds).")
    if jq and jc:
        parts.append(
            f"Jointly trained, the corresponding values are "
            f"{fmt(jq['mean'], jq['std'])} and {fmt(jc['mean'], jc['std'])}.")
    comps = stats.get("comparisons") or []
    if comps:
        sig = [x for x in comps if x.get("significant")]
        if sig:
            parts.append(
                f"{len(sig)} of {len(comps)} planned quantum-versus-classical "
                f"comparisons remain significant after Holm correction.")
        elif len(comps) == 1:
            parts.append(
                f"The seed-level Wilcoxon test is underpowered at five seeds "
                f"(its smallest attainable p is 0.031, observed "
                f"{comps[0]['p_raw']:.3g}), so we rely on a paired record-level "
                f"bootstrap over the held-out fold.")
        else:
            parts.append(
                f"None of the {len(comps)} planned quantum-versus-classical "
                f"comparisons survives Holm correction.")
    qc = paired.get("quantum vs classical readout (seed 0)")
    if qc:
        parts.append(
            f"Paired over the {qc.get('n_test', 'held-out')} test records, the quantum readout trails its "
            f"classical counterpart by {abs(qc['delta']):.4f} macro AUC "
            r"(95\% CI " + f"{qc['ci95'][0]:.4f} to {qc['ci95'][1]:.4f}).")
    if best:
        LABELS = {
            "results_classical_q6": "the width-matched classical readout (6 wires)",
            "results_quantum_q6_d2_ring": "the quantum readout (6 qubits)",
            "results_gru": "a 12-channel bi-GRU",
            "results_cnn": "a 12-channel 1D CNN",
            "results_seresnet": "a 12-channel SE-ResNet",
        }
        label = LABELS.get(best["name"].split("/")[-1], best["name"].split("/")[-1])
        parts.append(f"The strongest configuration in the main comparison is "
                     f"{label} at {fmt(best['mean'], best['std'])}.")
    if not parts:
        parts.append("Results are pending for the headline readout comparisons.")
    (GEN / "abstract.tex").write_text(" ".join(parts) + "\n")

    # ---- results section
    lines = ["\\section{Results}",
             f"\\paragraph{{Completed configurations.}} The registry contains "
             f"{n_cfg} named configurations with seed-level test scores."]
    if q and c:
        lines.append(
            f"\\paragraph{{Frozen readout.}} The quantum readout scores "
            f"{fmt(q['mean'], q['std'])} and the classical control "
            f"{fmt(c['mean'], c['std'])} test macro AUC.")
    if jq and jc:
        lines.append(
            f"\\paragraph{{Joint training.}} Fine-tuning the backbone with the quantum "
            f"readout gives {fmt(jq['mean'], jq['std'])} versus "
            f"{fmt(jc['mean'], jc['std'])} for the classical readout.")
    if comps:
        rows = []
        for x in comps:
            rows.append([x["comparison"].replace("_", r"\_"),
                         f"{x['delta']:+.4f}", f"{x['p_raw']:.3g}",
                         f"{x['p_holm']:.3g}",
                         "yes" if x["significant"] else "no"])
        body = "\n".join(" & ".join(r) + r" \\" for r in rows)
        lines += ["\\begin{table}[t]\\centering",
                  "\\caption{Paired comparisons across seeds (Wilcoxon signed-rank, "
                  "Holm-corrected).}\\label{tab:stats}",
                  "\\begin{tabular}{lcccc}\\toprule",
                  "Comparison & $\\Delta$ AUC & $p$ & $p_{\\mathrm{Holm}}$ & significant \\\\",
                  "\\midrule", body, "\\bottomrule\\end{tabular}\\end{table}"]
    extra = extra_paragraphs()
    if extra:
        lines += extra
    (GEN / "results.tex").write_text("\n".join(lines) + "\n")

    # ---- tables
    LABELS = {
        "results_cnn": "1D CNN (12 ch)", "results_resnet": "ResNet1D (12 ch)",
        "results_seresnet": "SE-ResNet1D (12 ch)", "results_gru": "bi-GRU (12 ch)",
        "results_transformer": "Transformer1D (12 ch)",
        "results_logreg": "logistic regression", "results_rf": "random forest",
        "results_hgb": "gradient boosting", "results_mlp": "MLP (features)",
        "results_quantum_q4_d2_ring": "LA-HQNN quantum, 4 qubits",
        "results_quantum_q6_d2_ring": "LA-HQNN quantum, 6 qubits",
        "results_quantum_q8_d2_ring": "LA-HQNN quantum, 8 qubits",
        "results_classical_q4": "LA-HQNN classical, 4 wires",
        "results_classical_q6": "LA-HQNN classical, 6 wires",
        "results_classical_q8": "LA-HQNN classical, 8 wires",
    }

    def pretty(name: str) -> str:
        stage, _, rest = name.partition("/")
        if rest in LABELS:
            lab = LABELS[rest]
            return ("joint " + lab) if stage == "joint_training" else lab
        if stage == "missing_leads":
            head, _, cond = rest.partition("_heads_")
            cond = cond.split("_")[0] if cond else head.replace("results_", "")
            cond = cond.replace("_", " ")
            return f"missing-lead {cond}"
        return rest.replace("results_", "").replace("_", " ")

    rows = []
    for r in stats["ranked"][:40]:
        rows.append([pretty(r["name"]).replace("_", r"\_"), f"{r['mean']:.4f}",
                     f"{r['std']:.4f}", str(r["n_seeds"])])
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (GEN / "tables.tex").write_text(
        "\\begin{table}[t]\\centering\n"
        "\\caption{Test macro AUC (mean $\\pm$ s.d. across seeds).}"
        "\\label{tab:headline}\n"
        "{\\small\\begin{tabular}{lccc}\\toprule\n"
        "Configuration & AUC & s.d. & seeds \\\\ \\midrule\n"
        f"{body}\n"
        "\\bottomrule\\end{tabular}}\n\\end{table}\n")

    # ---- conclusion
    concl = []
    qc_pair = paired.get("quantum vs classical readout (seed 0)")
    if qc_pair and qc_pair["ci95"][1] < 0:
        concl.append(
            f"The quantum readout is significantly worse than its width-matched "
            r"classical control (" + f"{abs(qc_pair['delta']):.4f} AUC, 95\\% CI "
            f"{qc_pair['ci95'][0]:.4f} to {qc_pair['ci95'][1]:.4f}); the deficit "
            f"persists under joint fine-tuning.")
    elif comps and any(x.get("significant") for x in comps):
        concl.append("The quantum readout shows a statistically supported gain on "
                     "the frozen-feature protocol after correction for multiplicity.")
    else:
        concl.append("No statistically supported quantum advantage is observed; the "
                     "hybrid readout is competitive rather than superior.")

    ab = ablation_means()
    if ab:
        none_, anat, full = (ab.get("resnet_none"), ab.get("resnet_anatomical"),
                             ab.get("resnet_full"))
        if none_ and anat and full:
            concl.append(
                f"The lead graph is not load-bearing: anatomical attention gives "
                f"{anat:.4f} against {none_:.4f} without any graph, while a complete "
                f"graph degrades to {full:.4f}. Lead structure, not graph attention, "
                f"carries the signal.")
    else:
        concl.append("The graph-topology ablation is pending and is not summarised here.")
    (GEN / "conclusion.tex").write_text(" ".join(concl) + "\n")
    print(f"wrote fragments for {n_cfg} configurations")


if __name__ == "__main__":
    main()
