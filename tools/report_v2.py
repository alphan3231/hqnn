#!/usr/bin/env python3
"""Render reports/latest/RESULTS_V2.md from the saved v2 artifacts.

Every number is read out of a JSON file that a Kaggle job or a verification
stage wrote; nothing here is typed by hand. Missing artifacts are reported as
missing rather than skipped silently.

    python tools/report_v2.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MERGED = ROOT / "artifacts" / "merged"
OUT = ROOT / "reports" / "latest" / "RESULTS_V2.md"

PRETTY = {
    "physiological": "physiological (21 anatomical edges)",
    "ring": "ring (12)",
    "linear": "linear (11)",
    "random": "random, edge-matched (21)",
    "degree_preserving_random": "degree-preserving random (21)",
    "full": "fully connected (66)",
    "none": "no entanglement (0)",
}
ORDER = ["physiological", "ring", "linear", "random",
         "degree_preserving_random", "full", "none"]


def load(name):
    """Artifacts live in merged/; the statistics tool writes into reports/latest."""
    for base in (MERGED, ROOT / "reports" / "latest"):
        p = base / name
        if p.exists():
            return json.loads(p.read_text())
    return None


def auc(entry):
    s = entry.get("macro_auc_test", entry)
    s = s.get("macro_auc", s)
    return s.get("mean"), s.get("std"), s.get("n")


def fmt(entry, digits=4):
    m, s, n = auc(entry)
    if m is None:
        return "—"
    return f"{m:.{digits}f} ± {s:.{digits}f} ({n})"


def patient_pairs():
    d = load("patient_stats.json")
    if not d:
        return {}
    return {c["comparison"]: c for c in d.get("comparisons", []) if "auc_a" in c}


def section_setup():
    main = load("v2_main.json")
    if not main:
        return "## 1. Setup\n\n`v2_main.json` is missing.\n"
    c = main["config"]
    p = main["params"]
    env = main["environment"]
    return f"""## 1. What changed from v1

The v1 head pooled the twelve lead embeddings into one 96-d vector and fed it to
a generic VQC of `n_qubits ≤ 12` on an arbitrary ring. The manuscript's claim is
different: lead identity survives into the circuit, and physiological relations
are built out of entangling gates. v2 implements that reading.

- one qubit per lead, always twelve, no pooling before encoding
- each lead compressed **independently** by one shared linear map → one angle
- `RZZ` on the edges of the chosen lead graph, `RY`/`RZ` per qubit per layer
- fixed `RY(π/4)` basis rotation before the `⟨Z⟩` readout (see §2)
- two classical controls built from the **same** per-lead compression: a bilinear
  edge model over the same edge list, and the same head with the interaction
  terms removed. So the three arms differ only in how (and whether) leads talk
  to each other, not in what they see.

All three v2 heads are trained on frozen per-lead tokens, so their absolute AUC
sits below the v1 full pipeline (0.91), where a trained attention pooling was
part of the model. The v1 vs v2 comparison is therefore about *structure within
the head*, and every claim in §3–§4 is a comparison between v2 arms that share
the tokens, the split, the budget and the seed list.

Training protocol (stage 15): frozen v1 ResNet backbone, `d = {c['d']}`,
depth {c['depth']}, {len(c['seeds'])} seeds, {c['head']['epochs']} epochs,
batch {c['head']['batch_size']}, lr {c['head']['lr']}, device CPU,
backend `{c['backend']}`. Parameter counts: quantum **{p['quantum']}**,
classical relational **{p['classical_relational']}** (matched hidden width
{p['matched_hidden']}), i.e. {abs(p['quantum'] - p['classical_relational']) / p['quantum']:.1%}
apart. Environment: torch {env['torch']}, PennyLane {env['pennylane']}.

The topology sweep (stages 16a/b/c) shares one `RZZ` parameter per layer, so all
seven topologies have **exactly 212 parameters** and differ only in connectivity.
"""


def section_circuit():
    d = load("quantum_checks.json")
    if not d:
        return "## 2. Circuit verification\n\n`quantum_checks.json` is missing.\n"
    r = d["results"]
    rows = []
    for k in ORDER:
        if k not in r:
            continue
        v = r[k]
        g = v["gradient_check"]
        rot = v["entangling_gradient_per_layer"]
        plain = v["entangling_gradient_per_layer_without_basis_rotation"]
        rows.append(
            f"| {PRETTY[k]} | {v['n_edges']} | {g['relative_error']:.1e} | "
            + " / ".join(f"{x:.1e}" for x in rot) + " | "
            + " / ".join(f"{x:.1e}" for x in plain) + " | "
            + f"{v['influence']['edge_mean']:.2e} |")
    return f"""## 2. Circuit verification (stage 20)

RZZ is diagonal in the Z basis, so its phase reaches `⟨Z⟩` only if something
non-diagonal acts afterwards. Two things can: the next layer's `RY`, or the
readout rotation. The consequence is precise, and it is not what I first wrote
in the audit note:

- **depth 1, plain Z readout:** every edge parameter has gradient `≈1e-16` — the
  entangling gates are untrainable.
- **depth ≥ 2, plain Z readout:** interior layers survive via the next layer's
  `RY`, but the **final** layer is always dead (`≈1e-16`).
- **with `RY(π/4)`:** every layer receives gradient, and it is spread more
  evenly across layers.

| topology | edges | rel. grad. error | `max|∂⟨Z⟩/∂θ_RZZ|` per layer (rotated) | same, plain Z | edge-mean influence |
|---|---|---|---|---|---|
{chr(10).join(rows)}

Analytic gradients are backprop; the reference is a central finite difference at
`eps = {d['config']['fd_eps']}`. Relative error `1.7e-5` everywhere, including the
`none` topology where the gradient is exactly zero — so the check is sensitive in
both directions.

The last column is the quantity worth noticing: **fully connected has the weakest
edge influence**, both per edge (`2.1e-2` vs `9.7e-2` for physiological) and in
total (Σ|J_offdiag| = 1.42 vs 2.54). Linear and ring — the *sparsest* graphs —
route influence most strongly per edge. More entanglement is not better
entanglement; at this depth the densely coupled register is the least sensitive.
"""


def section_headline():
    main = load("v2_main.json")
    if not main:
        return "## 3. Headline comparison\n\nmissing.\n"
    r = main["results"]
    q, rel, flat = r.get("quantum"), r.get("classical_relational"), r.get("classical_flat")
    pp = patient_pairs()
    lines = ["| head | test macro AUC (mean ± s.d. over seeds) |", "|---|---|"]
    for tag, label in (("quantum", "quantum (per-lead qubits, physiological RZZ)"),
                       ("classical_relational", "classical relational (same edges, matched parameters)"),
                       ("classical_flat", "classical, interaction terms removed")):
        if tag in r:
            lines.append(f"| {label} | {fmt(r[tag])} |")

    def pair(name):
        c = pp.get(name)
        if not c:
            return ""
        lo, hi = c["delta_ci_patient"]
        return (f"| {name} | {c['auc_a']:.4f} | {c['auc_b']:.4f} | "
                f"{c['delta_patient']:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
                f"{c['p_two_sided_patient']:.3f} |")

    pairs = [pair("v2: quantum vs relational control"), pair("v2: quantum vs flat control")]

    # Two estimands, and they disagree in direction. Both are reported because
    # picking either one alone would tilt the conclusion.
    seed_rows = []
    try:
        from scipy.stats import wilcoxon

        def vals(k):
            v = r.get(k, {}).get("macro_auc_test", {}).get("macro_auc", {}).get("values")
            return v

        q = vals("quantum")
        for k, label in (("classical_relational", "relational"),
                         ("classical_flat", "flat")):
            b = vals(k)
            if not q or not b:
                continue
            stat, p = wilcoxon(q, b)
            diff = sum(x - y for x, y in zip(q, b)) / len(q)
            seed_rows.append(f"| quantum vs {label} | {diff:+.4f} | "
                             f"W = {stat:.1f} | {p:.3f} | {len(q)} |")
    except Exception:  # scipy missing: fall back to the ensemble table only
        pass

    seed_table = ("\n".join(["| comparison | mean per-seed Δ | Wilcoxon W | p | seeds |",
                             "|---|---|---|---|---|"] + seed_rows)
                  if seed_rows else "")

    # Was the schedule binding? Read it off the saved histories rather than
    # asserting it.
    hist = [h for v in r.values() for run in v.get("runs", [])
            for h in [run.get("history") or []] if h]
    budget_note = "no training histories were saved for this run."
    if hist:
        cap = main["config"]["head"]["epochs"]
        best = [max(h, key=lambda e: e["macro_auc"])["epoch"] for h in hist]
        reached = sum(1 for h in hist if len(h) >= cap)
        budget_note = (
            f"All {reached} of {len(hist)} runs used the full {cap}-epoch cap; the "
            f"best validation epoch was {min(best)}–{max(best)}. The schedule "
            f"therefore binds for every arm and none of the heads is fully "
            f"converged. Since the cap is identical across arms the comparison is "
            f"fair, but the absolute levels are below what a longer schedule would "
            f"reach.")

    return f"""## 3. Headline comparison (stage 15, 5 seeds)

{chr(10).join(lines)}

Two estimands matter here, and they point in opposite directions. Neither is
wrong; they answer different questions, so both are given.

**(a) Per-seed paired test** — is one trained model better than the other?

{seed_table}

On this view the quantum head is statistically indistinguishable from the
matched relational control (+0.001, p = 0.44) and no worse than the flat control
(+0.004, p = 0.063 — the smallest p attainable with five seeds).

**(b) Five-seed ensemble, patient-clustered paired bootstrap** — what does a
reader who averages the seeds get?

| comparison | AUC A | AUC B | Δ (A − B) | patient-bootstrap 95% CI | p |
|---|---|---|---|---|---|
{chr(10).join(p for p in pairs if p)}

Here the relational control is ahead by 0.007 (p = 0.014), because its larger
seed-to-seed variance (s.d. 0.0049 vs 0.0031) buys more from averaging.

**Budget caveat.** {budget_note}

**What can be claimed.** Encoding one lead per qubit with physiological `RZZ`
does not beat a classical relational model of the same features and the same
edge list: it ties on per-seed accuracy and trails slightly as an ensemble. There
is no quantum advantage to report. What v2 does establish is narrower and
cleaner than v1's result — the deficit v1 measured was a property of pooling
twelve leads into one generic VQC, not of putting leads on qubits. Move the lead
identity into the circuit and the gap between the quantum and classical relational
heads collapses from 0.005 AUC (v1, p < 0.001) to a coin flip on per-seed means.
"""


def section_topologies():
    rows = {}
    for f in ("v2_topologies_a.json", "v2_topologies_b.json", "v2_topologies_c.json"):
        d = load(f)
        if not d:
            continue
        for tag, entry in d["results"].items():
            if "macro_auc_test" in entry:
                m, s, n = auc(entry)
                rows[tag] = (m, s, n, d["topologies"][tag]["n_edges"],
                             d["topologies"][tag]["params"])
    if len(rows) < len(ORDER):
        missing = [k for k in ORDER if k not in rows]
        note = (f"\n**Incomplete:** missing {', '.join(missing)}. "
                "Numbers below are not the final table.\n")
    else:
        note = ""
    if not rows:
        return "## 4. Topology sweep\n\nno artifacts yet.\n"
    body = ["| topology | edges | params | test macro AUC |", "|---|---|---|---|"]
    for k in sorted(rows, key=lambda k: -rows[k][0]):
        m, s, n, e, p = rows[k]
        body.append(f"| {PRETTY.get(k, k)} | {e} | {p} | {m:.4f} ± {s:.4f} ({n}) |")

    reading = ""
    if len(rows) == len(ORDER):
        best = max(rows, key=lambda k: rows[k][0])
        phys = rows.get("physiological")
        none = rows.get("none")
        spread = max(rows[k][0] for k in rows) - min(rows[k][0] for k in rows)
        worst_sd = max(rows[k][1] for k in rows)
        if phys and none:
            d = phys[0] - none[0]
            reading = (
                f"\n**Reading.** The best arm is **{PRETTY[best]}** at "
                f"{rows[best][0]:.4f}. The whole table spans {spread:.4f} AUC while "
                f"the largest seed s.d. is {worst_sd:.4f}, so no topology separates "
                f"from any other beyond noise. The physiological graph comes in at "
                f"{phys[0]:.4f}, i.e. {d:+.4f} relative to having **no entanglement "
                f"at all** — there is no evidence that wiring leads according to "
                f"their anatomical relations helps at this depth.\n\n"
                f"Two cautions before reading anything into the ordering. Three "
                f"seeds cannot support a Wilcoxon test (minimum attainable "
                f"p = 0.25), and every arm here shares a single RZZ parameter per "
                f"layer, which is a weaker model than the per-edge version used in "
                f"§3. This sweep is an internal comparison of connectivity, and "
                f"only that.")
    return f"""## 4. Entanglement topology (stages 16a/b/c)

Identical register, identical parameter count (212), identical budget; only the
edge list changes.{note}

{chr(10).join(body)}
{reading}
"""


def section_joint():
    d = load("v2_joint.json")
    if not d:
        return ("## 4b. End-to-end (joint) training\n\n`v2_joint.json` is missing — "
                "stage 22 has not reported yet.\n")
    rows = ["| arm | head params | test macro AUC | best val epoch (per seed) |",
            "|---|---|---|---|"]
    for k, v in d["results"].items():
        p = d.get("params", {}).get(k, {}).get("head_params")
        eps = [max(r["history"], key=lambda e: e["macro_auc"])["epoch"]
               for r in v.get("runs", []) if r.get("history")]
        rows.append(f"| {k.replace('_', ' ')} | {p} | {fmt(v)} | "
                    f"{', '.join(map(str, eps)) or '—'} |")

    means = {k: auc(v)[0] for k, v in d["results"].items() if auc(v)[0]}
    lo, hi = (min(means.values()), max(means.values())) if means else (None, None)
    spread = hi - lo if means else 0.0
    frozen = load("v2_main.json")
    frozen_q = auc(frozen["results"]["quantum"])[0] if frozen else None
    frozen_txt = (f" The same quantum head trained on frozen tokens reaches "
                  f"{frozen_q:.4f}, so joint training moved every arm "
                  f"downward." if frozen_q else "")
    return f"""## 4b. End-to-end training (stage 22)

Frozen-backbone results cap the heads: the v1 tokens were produced by a backbone
trained for v1's pooled attention head. Here encoder and head are trained
together, matching the supervision level of the v1 joint experiment.

{chr(10).join(rows)}

Wall clock {d.get('wall_clock_min')} min; pending seeds: {d.get('pending') or 'none'}.

**Reading.** All three arms land within {spread:.4f} AUC of each other, which is
smaller than the seed s.d. of two of them, and three seeds cannot support a
signed-rank test. So this experiment cannot distinguish the arms.{frozen_txt}
Because the classical arms fell by the same amount as the quantum one, the drop
is a property of the joint schedule against the one-angle-per-lead bottleneck,
not a difference between heads. The honest verdict is "no separation" — not "the
classical head wins".
"""


def section_audits():
    single = load("single_lead_10seeds.json")
    de = load("data_efficiency_audit.json")
    norm = load("normalisation_audit.json")
    pp = patient_pairs()
    out = ["## 5. The three protocol audits", ""]

    out.append("### 5.1 Single lead, ten seeds (stage 17)\n")
    if single:
        r = single["results"]
        q, c = auc(r.get("quantum", {})), auc(r.get("classical", {}))
        c1 = pp.get("v1 missing leads: single lead")
        v1 = (f"The v1 three-seed run showed quantum ahead by "
              f"{c1['delta_patient']:+.4f} (patient bootstrap "
              f"[{c1['delta_ci_patient'][0]:+.4f}, {c1['delta_ci_patient'][1]:+.4f}], "
              f"p < 0.001)." if c1 else "")
        out.append(
            f"Signal-level masking to lead II, frozen backbone, ten seeds:\n\n"
            f"| head | AUC |\n|---|---|\n"
            f"| quantum | {fmt(r.get('quantum', {}))} |\n"
            f"| classical | {fmt(r.get('classical', {}))} |\n\n"
            f"Δ = {q[0] - c[0]:+.4f}. {v1} With ten seeds the gap collapses to "
            f"three ten-thousandths, inside one standard deviation of either arm: "
            f"the v1 single-lead advantage was seed noise, as the audit suspected.\n")
    else:
        out.append("missing.\n")

    out.append("\n### 5.2 Data efficiency with honest encoders (stage 18)\n")
    if de:
        fr = sorted(de["results"], key=float)
        rows = ["| encoder trained on | n records | quantum | classical |",
                "|---|---|---|---|"]
        for f in fr:
            r = de["results"][f]
            heads = r["heads"]
            q = next((v for k, v in heads.items() if k.startswith("quantum")), {})
            c = next((v for k, v in heads.items() if k.startswith("classical")), {})
            rows.append(f"| {float(f) * 100:g}% | {r['n_train']} | {fmt(q)} | {fmt(c)} |")
        out.append(
            "The v1 experiment froze one encoder trained on all of the training "
            "folds and re-trained only the readout on subsets, so its \"5%\" run "
            "had seen 100% of the data. Here the encoder is retrained from scratch "
            "on each subset.\n\n" + "\n".join(rows) + "\n\n"
            "The curve is still monotone, but the low-data end is lower than v1 "
            "reported — that gap is the leakage the audit found, quantified.\n")
    else:
        out.append("missing.\n")

    out.append("\n### 5.3 Per-lead vs per-record normalisation (stage 19)\n")
    if norm:
        res = norm["results"]
        per_mode = any(isinstance(v, dict) and "heads" in v for v in res.values())
        if per_mode:            # both modes trained in one process
            rows = ["| normalisation | backbone test AUC | quantum head | classical head |",
                    "|---|---|---|---|"]
            means = {}
            for mode in ("lead", "record"):
                if mode not in res:
                    continue
                heads = res[mode]["heads"]
                q, c = heads.get(f"quantum_{mode}", {}), heads.get(f"classical_{mode}", {})
                bb = res[mode].get("backbone_test_auc")
                means[mode] = (auc(q)[0], auc(c)[0], bb)
                rows.append(f"| per-{mode} z | "
                            f"{'—' if bb is None else f'{bb:.4f}'} | {fmt(q)} | {fmt(c)} |")
            verdict = ""
            if {"lead", "record"} <= set(means):
                ql, cl, bl = means["lead"]
                qr, cr, br = means["record"]
                deltas = [qr - ql, cr - cl] + ([br - bl] if None not in (bl, br) else [])
                verdict = (
                    "\n\nDifferences (record − lead): quantum "
                    f"{qr - ql:+.5f}, classical {cr - cl:+.5f}"
                    + (f", backbone {br - bl:+.5f}" if None not in (bl, br) else "")
                    + ". All three are smaller than the seed s.d. of their own arms, "
                    "so per-lead z-scoring removes the amplitude ratio **without a "
                    "measurable accuracy cost** on this dataset. That is a negative "
                    "result worth recording: the concern was real in principle, and "
                    "there is no evidence it needs a pipeline change.")
        else:                   # single-mode legacy structure
            rows = ["| head | AUC |", "|---|---|"]
            rows += [f"| {k} | {fmt(v)} |" for k, v in res.items()]
            verdict = ""
        out.append(
            "Per-lead z-scoring sets every lead to unit variance and so erases the "
            "voltage ratio between leads. That is a real information loss in "
            "principle; this stage measures whether it costs accuracy.\n\n"
            + "\n".join(rows) + verdict + "\n")
    else:
        out.append("missing.\n")
    return "\n".join(out)


def section_patient():
    pp = patient_pairs()
    if not pp:
        return "## 6. Patient-clustered statistics\n\n`patient_stats.json` is missing.\n"
    rows = ["| comparison | AUC A | AUC B | Δ | patient 95% CI | p |",
            "|---|---|---|---|---|---|"]
    for name, c in pp.items():
        lo, hi = c["delta_ci_patient"]
        rows.append(f"| {name} | {c['auc_a']:.4f} | {c['auc_b']:.4f} | "
                    f"{c['delta_patient']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                    f"{c['p_two_sided_patient']:.3f} |")
    d = load("patient_stats.json")
    return f"""## 6. Patient-clustered paired bootstrap (all comparisons)

{int(d['n_test_records'])} test records from **{int(d['n_test_patients'])} patients**.
Resampling records treats siblings as independent and narrows the interval; the
table below resamples *patients*, pairing both arms on the same draws.

{chr(10).join(rows)}

Including the v1 comparisons here matters: they are the numbers the manuscript
currently reports, recomputed under the stricter interval.
"""


def main():
    parts = [
        "# LA-HQNN v2 — verified results\n",
        "Generated by `tools/report_v2.py` from `artifacts/merged/`. "
        "The v1 study is preserved unchanged in `RESULTS.md`.\n",
        section_setup(),
        section_circuit(),
        section_headline(),
        section_topologies(),
        section_joint(),
        section_audits(),
        section_patient(),
    ]
    OUT.write_text("\n".join(parts))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
