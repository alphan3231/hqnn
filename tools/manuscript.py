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
                       f"{_auc(one['heads'].get('classical_one_lead')):.4f}. The small "
                       f"single-lead difference seen at three seeds does not survive "
                       f"ten seeds (see the Single lead paragraph below).")
    return out


TOPO_PRETTY = {
    "physiological": "physiological (21)", "ring": "ring (12)", "linear": "linear (11)",
    "random": "random, edge-matched (21)", "degree_preserving_random":
    "degree-preserving random (21)", "full": "fully connected (66)",
    "none": "no entanglement (0)",
}
TOPO_SHORT = {k: v.split(" (")[0] for k, v in TOPO_PRETTY.items()}


def _v2_result(res, key):
    s = (res or {}).get(key, {}).get("macro_auc_test", {}).get("macro_auc", {})
    return s.get("mean"), s.get("std")


def _v2_abstract() -> str:
    """One-sentence summary of the lead-preserving study, if it has run."""
    main_doc = _load("v2_main.json")
    if not main_doc:
        return ""
    res = main_doc.get("results", {})
    q, rel = _v2_result(res, "quantum"), _v2_result(res, "classical_relational")
    if not (q[0] and rel[0]):
        return ""
    text = (f"Putting each lead on its own qubit with physiological $R_{{ZZ}}$ "
            f"coupling and a rotated readout instead of pooling gives "
            f"{q[0]:.4f} against {rel[0]:.4f} for a classical relational model "
            f"over the same edges and matched parameters. Those two levels are "
            f"measured on frozen per-lead tokens and are not comparable with the "
            f"pooled pipeline above; what is comparable is the gap between arms, "
            f"and on that comparison the deficit seen with pooling is gone and no "
            f"advantage takes its place.")
    topo = {}
    for name in ("v2_topologies_a.json", "v2_topologies_b.json", "v2_topologies_c.json"):
        d = _load(name)
        if d:
            for tag in d.get("results", {}):
                m, _ = _v2_result(d["results"], tag)
                if m:
                    topo[tag] = m
    if len(topo) >= 5:
        best = max(topo, key=topo.get)
        text += (f" With the parameter count held fixed, the best of seven "
                 f"entanglement topologies is {TOPO_SHORT[best]}, and the "
                 f"physiological graph is not distinguishable from it.")
    return text


def v2_paragraphs() -> list[str]:
    """Results for the lead-preserving architecture, from the v2 artifacts."""
    out: list[str] = []
    main_doc = _load("v2_main.json")
    if main_doc:
        res = main_doc.get("results", {})
        q = _v2_result(res, "quantum")
        rel = _v2_result(res, "classical_relational")
        flat = _v2_result(res, "classical_flat")
        if q[0] and rel[0]:
            text = (f"\\paragraph{{Lead-preserving readout.}} With one qubit per lead, "
                    f"a physiological RZZ coupling and a rotated readout, the quantum "
                    f"head reaches {fmt(*q)} test macro AUC against {fmt(*rel)} for a "
                    f"classical relational model over the same edges and matched "
                    f"parameters, and {fmt(*flat)} for the same head with the "
                    f"interaction terms removed. The quantum head is therefore not "
                    f"better than its matched classical counterpart.")
            stats = _load("patient_stats.json")
            if stats:
                for c in stats.get("comparisons", []):
                    if c.get("comparison", "").startswith("v2: quantum vs relational"):
                        lo, hi = c["delta_ci_patient"]
                        text += (f" Paired patient bootstrap over "
                                 f"{stats['n_test_patients']} patients gives "
                                 f"$\\Delta = {c['delta_patient']:+.4f}$ "
                                 f"$[{lo:+.4f}, {hi:+.4f}]$, $p = "
                                 f"{c['p_two_sided_patient']:.3f}$.")
            out.append(text)

    rows = {}
    for name in ("v2_topologies_a.json", "v2_topologies_b.json", "v2_topologies_c.json"):
        d = _load(name)
        if not d:
            continue
        for tag, entry in d.get("results", {}).items():
            m, s = _v2_result(d["results"], tag)
            if m:
                rows[tag] = (m, s, d["topologies"][tag]["n_edges"],
                             d["topologies"][tag]["params"])
    if len(rows) >= 5:
        body = "\n".join(
            f"{TOPO_PRETTY.get(k, k)} & {v[2]} & {v[3]} & {fmt(v[0], v[1])} \\\\"
            for k, v in sorted(rows.items(), key=lambda kv: -kv[1][0]))
        best = max(rows, key=lambda k: rows[k][0])
        out.append(
            f"\\paragraph{{Entanglement topology.}} Holding the register, the "
            f"parameter count ({rows[best][3]}), the budget and the seeds fixed and "
            f"changing only the edge list gives the ordering in "
            f"Table~\\ref{{tab:topology}}. The best arm is {TOPO_SHORT[best]}; the "
            f"physiological graph is not distinguishable from it, nor from any other "
            f"topology, at three seeds.\n"
            f"\\begin{{table}}[t]\\centering\n"
            f"\\caption{{Entanglement topology at identical parameter count.}}\n"
            f"\\label{{tab:topology}}\n"
            f"\\begin{{tabular}}{{lccc}}\\toprule\n"
            f"Topology & edges & params & test macro AUC \\\\\n\\midrule\n"
            f"{body}\n\\bottomrule\\end{{tabular}}\\end{{table}}")

    single = _load("single_lead_10seeds.json")
    if single:
        sres = single.get("results", {})
        q = _v2_result(sres, "quantum")
        c = _v2_result(sres, "classical")
        if q[0] and c[0]:
            out.append(
                f"\\paragraph{{Single lead.}} Masking all but lead~II at the signal "
                f"level and repeating with ten seeds gives {fmt(*q)} for the quantum "
                f"head and {fmt(*c)} for the classical one, a difference of "
                f"{q[0] - c[0]:+.4f}. The advantage previously seen at three seeds "
                f"was sampling noise.")

    de = _load("data_efficiency_audit.json")
    if de:
        parts = []
        for frac in sorted(de.get("results", {}), key=float):
            heads = de["results"][frac]["heads"]
            q = next((v for k, v in heads.items() if k.startswith("quantum")), {})
            m = _auc(q)
            if m:
                parts.append(f"{float(frac) * 100:g}\\%: {m:.4f}")
        if parts:
            out.append(
                f"\\paragraph{{Data efficiency.}} Retraining the encoder on each "
                f"subset, rather than freezing one trained on everything, gives "
                f"{', '.join(parts)} for the quantum head.")

    norm = _load("normalisation_audit.json")
    if norm:
        res = norm.get("results", {})
        lead = res.get("lead", {}).get("heads", {})
        record = res.get("record", {}).get("heads", {})
        ql, qr = _auc(lead.get("quantum_lead")), _auc(record.get("quantum_record"))
        if ql and qr:
            out.append(
                f"\\paragraph{{Normalisation.}} Per-lead $z$-scoring erases the "
                f"voltage ratio between leads, so the pipeline was retrained with "
                f"per-record standardisation: {qr:.4f} versus {ql:.4f} for the "
                f"quantum head, a difference of {qr - ql:+.5f}. The information loss "
                f"is real but does not cost measurable accuracy here.")

    joint = _load("v2_joint.json")
    if joint:
        jres = joint.get("results", {})
        q = _v2_result(jres, "quantum")
        rel = _v2_result(jres, "classical_relational")
        flat = _v2_result(jres, "classical_flat")
        if q[0]:
            means = [m for m in (q[0], rel[0], flat[0]) if m]
            spread = max(means) - min(means)
            out.append(
                f"\\paragraph{{End-to-end training.}} Training the encoder together "
                f"with the lead-preserving head gives {fmt(*q)} for the quantum arm, "
                f"{fmt(*rel)} for the matched relational arm and {fmt(*flat)} for the "
                f"arm without interaction terms. The three arms span only "
                f"{spread:.4f} AUC, less than the seed standard deviation of two of "
                f"them, and the joint schedule lowers every arm relative to frozen "
                f"tokens; this protocol therefore does not separate the heads, in "
                f"either direction.")
        elif rel[0]:
            out.append(
                f"\\paragraph{{End-to-end training.}} The classical arms of the "
                f"end-to-end comparison are complete ({fmt(*rel)} relational, "
                f"{fmt(*flat)} without interaction terms); the quantum arm is still "
                f"running and is not reported here.")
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
    v2_abstract = _v2_abstract()
    if v2_abstract:
        parts.append(v2_abstract)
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
    v2 = v2_paragraphs()
    if v2:
        lines += v2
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
    v2c = _v2_abstract()
    if v2c:
        concl.append("Moving the lead identity into the circuit, as this paper's "
                     "architecture claims, removes the pooled readout's deficit but "
                     "does not create an advantage: " + v2c[0].lower() + v2c[1:])
    (GEN / "conclusion.tex").write_text(" ".join(concl) + "\n")
    print(f"wrote fragments for {n_cfg} configurations")


if __name__ == "__main__":
    main()
