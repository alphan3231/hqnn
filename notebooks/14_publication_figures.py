"""LA-HQNN stage 14 — publication figures and LaTeX tables.

Consumes the JSON artifacts of stages 03-13 and writes vector figures plus
booktabs tables. Missing stages are skipped rather than fabricated.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

import os

ART = Path(os.environ.get("LAHQNN_ART") or artifacts_root())
OUT = Path(os.environ.get("LAHQNN_OUT") or "/kaggle/working")
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 120, "savefig.bbox": "tight", "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.5,
})
COLORS = {"quantum": "#2a6f97", "classical": "#e07a5f", "baseline": "#6c757d"}


def load(name):
    for base in (ART, OUT):
        p = base / name
        if p.exists():
            return json.loads(p.read_text())
    return None


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.svg")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name, flush=True)


def mean_std(entry):
    """Unwrap {macro_auc_test: {macro_auc: {mean, std}}} -> (mean, std)."""
    if not entry:
        return None, None
    s = entry.get("macro_auc_test", entry)
    if isinstance(s, dict) and isinstance(s.get("macro_auc"), dict):
        s = s["macro_auc"]
    if isinstance(s, dict) and "mean" in s:
        return s["mean"], s["std"]
    return None, None


# ---------------------------------------------------------------- figures
def fig_scaling(scaling):
    """Depth and entanglement-topology axes at a fixed 6-qubit register."""
    q = scaling["quantum"]
    pts = []
    for tag, v in q.items():
        cfg = v["config"]
        if cfg["n_qubits"] != 6:
            continue
        if cfg["depth"] == 2 and cfg["topo"] == "ring":
            continue  # reference point, drawn as a line instead
        m, s = mean_std(v)
        if m is None:
            continue
        label = (f"depth {cfg['depth']}" if cfg["topo"] == "ring"
                 else cfg["topo"].replace("_", "-"))
        pts.append((label, m, s))
    ref = next((mean_std(v) for v in q.values()
                if v["config"]["n_qubits"] == 6 and v["config"]["depth"] == 2
                and v["config"]["topo"] == "ring"), (None, None))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ys = list(range(len(pts)))
    ax.errorbar([p[1] for p in pts], ys, xerr=[p[2] for p in pts], fmt="o",
                ms=5, color=COLORS["quantum"], capsize=3, label="quantum readout")
    if ref[0] is not None:
        ax.axvline(ref[0], color="k", ls=":", lw=1, label="depth 2, ring (reference)")
    ax.set_yticks(ys, [p[0] for p in pts], fontsize=7)
    ax.invert_yaxis()
    lo = min(min(p[1] - p[2] for p in pts), ref[0] if ref[0] else 1e9)
    hi = max(max(p[1] + p[2] for p in pts), ref[0] if ref[0] else -1e9)
    ax.set_xlim(lo - 0.003, hi + 0.003)
    ax.set_xlabel("test macro AUC (6 qubits)")
    ax.legend(fontsize=6, frameon=False, loc="lower left")
    save(fig, "fig_depth_topology")


def fig_qubit_curve(scaling):
    q, ctrl = scaling["quantum"], scaling.get("classical_controls", {})
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    topo = "ring"
    pts = [(v["config"]["n_qubits"], *mean_std(v)) for v in q.values()
           if v["config"]["topo"] == topo and v["config"]["depth"] == 2]
    if not pts:
        return
    pts.sort()
    x = [p[0] for p in pts]
    ax.errorbar(x, [p[1] for p in pts], yerr=[p[2] for p in pts], marker="o",
                color=COLORS["quantum"], capsize=3, label="LA-HQNN (quantum head)")
    cx, cm, cs = [], [], []
    for tag, v in ctrl.items():
        m, s = mean_std(v)
        if m is not None:
            cx.append(v["config"]["n_qubits"]); cm.append(m); cs.append(s)
    if cx:
        order = np.argsort(cx)
        ax.errorbar(np.array(cx)[order], np.array(cm)[order], yerr=np.array(cs)[order],
                    marker="s", ls="--", color=COLORS["classical"], capsize=3,
                    label="classical control (same width)")
    ax.set_xlabel("qubits")
    ax.set_ylabel("test macro AUC")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "fig_qubit_scaling")


def fig_data_efficiency(de):
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    fracs = sorted(float(k) for k in de["results"])
    for head, color, label in (("quantum", COLORS["quantum"], "quantum head"),
                               ("classical", COLORS["classical"], "classical head")):
        xs, ys, errs = [], [], []
        for k, v in de["results"].items():
            for tag, res in v["heads"].items():
                if tag.startswith(head):
                    m, s = mean_std(res)
                    if m is not None:
                        xs.append(float(k)); ys.append(m); errs.append(s)
        if xs:
            o = np.argsort(xs)
            ax.errorbar(np.array(xs)[o], np.array(ys)[o], yerr=np.array(errs)[o],
                        marker="o", color=color, label=label, capsize=3)
    ax.set_xscale("log")
    ax.set_xlabel("fraction of training data")
    ax.set_ylabel("test macro AUC")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "fig_data_efficiency")


def fig_missing(miss):
    conds = list(miss["results"])
    order = ["all", "drop_V1", "drop_V2", "drop_V3", "drop_V4", "drop_V5", "drop_V6",
             "drop_I", "drop_II", "drop_III", "drop_aVR", "drop_aVL", "drop_aVF",
             "no_limb", "no_precordial", "limb_only", "two_lead", "one_lead"]
    conds = [c for c in order if c in conds]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    width = 0.4
    for i, (head, color) in enumerate((("quantum", COLORS["quantum"]),
                                       ("classical", COLORS["classical"]))):
        vals, errs = [], []
        for c in conds:
            entry = next((v for k, v in miss["results"][c]["heads"].items()
                          if k.startswith(head)), None)
            m, s = mean_std(entry)
            vals.append(m if m is not None else np.nan)
            errs.append(s if s is not None else 0)
        ax.bar(np.arange(len(conds)) + (i - 0.5) * width, vals, width, yerr=errs,
               color=color, label=f"{head} head", capsize=2)
    ax.set_xticks(range(len(conds)), conds, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("test macro AUC")
    ax.set_ylim(bottom=max(0.5, ax.get_ylim()[0]))
    ax.legend(fontsize=7, frameon=False)
    save(fig, "fig_missing_leads")


def fig_noise(noise):
    kinds = sorted({v["kind"] for v in noise["results"].values()})
    fig, axes = plt.subplots(1, len(kinds), figsize=(2.6 * len(kinds), 2.5),
                             squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        for head, color in (("quantum", COLORS["quantum"]),
                            ("classical", COLORS["classical"])):
            xs, ys = [], []
            for tag, v in noise["results"].items():
                if v["kind"] != kind:
                    continue
                for k, res in v["heads"].items():
                    if k.startswith(head):
                        m, _ = mean_std(res)
                        if m is not None:
                            xs.append(v["level"]); ys.append(m)
            if xs:
                o = np.argsort(xs)
                ax.plot(np.array(xs)[o], np.array(ys)[o], marker="o", color=color,
                        label=head, lw=1.4)
        ax.set_title(kind, fontsize=8)
        ax.set_xlabel("noise level")
        ax.set_ylabel("test macro AUC")
    axes[0][0].legend(fontsize=6, frameon=False)
    save(fig, "fig_ecg_noise")


def fig_quantum_noise(qn):
    """A: depolarising channels (trained under noise). B: finite-shot inference."""
    res = qn.get("results", qn)
    depol = res.get("depolarising", {})
    shots_doc = res.get("finite_shots", {})
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))

    ax = axes[0]
    by_q = {}
    for tag, v in depol.items():
        cfg = v.get("config", {})
        m, s = mean_std(v)
        if m is None:
            continue
        by_q.setdefault(cfg.get("n_qubits"), []).append((cfg.get("noise_p", 0.0), m, s))
    for nq in sorted(k for k in by_q if k):
        pts = sorted(by_q[nq])
        label = f"{nq} qubits" + ("" if len(pts) > 1 else " (single $p$ only)")
        ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                    marker="o", ms=3, capsize=2, label=label,
                    linestyle="-" if len(pts) > 1 else "none")
    ax.set_xlabel("depolarising probability $p$")
    ax.set_ylabel("test macro AUC")
    ax.set_title("trained under noise", fontsize=8)
    ax.legend(fontsize=6, frameon=False)

    ax = axes[1]
    by_q = {}
    for tag, v in shots_doc.items():
        m, s = mean_std(v)
        if m is None:
            continue
        q, kind = tag.split("_", 1)
        n_shot = 0 if kind == "analytic" else int(kind.replace("shots", ""))
        by_q.setdefault(q, []).append((n_shot, m, s))
    for q in sorted(by_q):
        pts = sorted(by_q[q])
        ax.errorbar(range(len(pts)), [p[1] for p in pts], yerr=[p[2] for p in pts],
                    marker="o", ms=3, capsize=2, label=f"{q} qubits")
    ax.set_xticks(range(3), ["analytic", "1024", "4096"])
    ax.set_xlabel("shots per circuit")
    ax.set_title("finite-shot inference", fontsize=8)
    axes[1].legend(fontsize=5.5, frameon=False)
    save(fig, "fig_quantum_noise")


def fig_ablation(abl):
    names, vals, errs = [], [], []
    variants = abl.get("variants", abl)
    for variant, v in variants.items():
        for head, res in (v.get("heads") or {}).items():
            m, s = mean_std(res)
            if m is not None:
                names.append(f"{variant}\n{head}")
                vals.append(m); errs.append(s)
    fig, ax = plt.subplots(figsize=(max(4.0, 0.55 * len(names)), 2.7))
    ax.barh(range(len(names)), vals, xerr=errs, color=COLORS["quantum"], capsize=2)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.set_xlabel("test macro AUC")
    ax.invert_yaxis()
    save(fig, "fig_ablation")


def fig_barren(bench):
    gv = bench.get("gradient_variance")
    if not isinstance(gv, dict):
        return
    topos = [t for t in ("linear", "ring", "all_to_all")
             if any(k.startswith(t + "|") for k in gv)]
    if not topos:
        return
    fig, axes = plt.subplots(1, len(topos), figsize=(2.6 * len(topos), 2.6),
                             sharey=True, squeeze=False)
    depths = sorted({int(k.split("|")[2][1:]) for k in gv if "|d" in k})
    cmap = plt.get_cmap("viridis")
    for ax, topo in zip(axes[0], topos):
        for i, depth in enumerate(depths):
            pts = sorted((int(k.split("|")[1][1:]), v["log10_grad_var"])
                         for k, v in gv.items()
                         if k.startswith(topo + "|") and k.split("|")[2] == f"d{depth}"
                         and "log10_grad_var" in v)
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3,
                    color=cmap(i / max(1, len(depths) - 1)), label=f"depth {depth}")
        ax.set_title(topo.replace("_", "-"), fontsize=9)
        ax.set_xlabel("qubits")
        ax.set_xticks(sorted({int(k.split("|")[1][1:]) for k in gv
                              if k.startswith(topo + "|")}))
    axes[0][0].set_ylabel("log10 var of init gradients")
    axes[0][-1].legend(fontsize=6, frameon=False, title="circuit", title_fontsize=6)
    save(fig, "fig_barren_plateau")


PRETTY = {
    "results_cnn": "1D CNN (12ch)", "results_resnet": "ResNet1D (12ch)",
    "results_seresnet": "SE-ResNet1D (12ch)", "results_gru": "bi-GRU (12ch)",
    "results_transformer": "Transformer1D (12ch)",
    "results_logreg": "logistic regression", "results_rf": "random forest",
    "results_hgb": "gradient boosting", "results_mlp": "MLP (features)",
    "results_quantum_q4_d2_ring": "LA-HQNN quantum 4q",
    "results_quantum_q6_d2_ring": "LA-HQNN quantum 6q",
    "results_quantum_q8_d2_ring": "LA-HQNN quantum 8q",
    "results_classical_q4": "LA-HQNN classical 4-wire",
    "results_classical_q6": "LA-HQNN classical 6-wire",
    "results_classical_q8": "LA-HQNN classical 8-wire",
}


def pretty(name: str) -> str:
    stage, _, rest = name.partition("/")
    if rest in PRETTY:
        label = PRETTY[rest]
        return f"joint {label}" if stage == "joint_training" else label
    if stage == "missing_leads":
        parts = rest.split("_heads_")
        if len(parts) == 2:
            cond = parts[0].replace("results_", "")
            head = parts[1].split("_")[0]
            return f"missing {cond} / {head}"
    return rest.replace("results_", "").replace("_", " ")


HEADLINE_STAGES = ("baselines", "quantum_training", "feature_baselines",
                   "joint_training")


def fig_headline(stats, baselines):
    ranked = [r for r in stats["ranked"]
              if r["name"].split("/")[0] in HEADLINE_STAGES][:14]
    names = [pretty(r["name"]) for r in ranked]
    vals = [r["mean"] for r in ranked]
    errs = [r["std"] for r in ranked]
    colors = [COLORS["quantum"] if "quantum" in n else
              COLORS["classical"] if "classical" in n else COLORS["baseline"]
              for n in names]
    fig, ax = plt.subplots(figsize=(5.2, 0.26 * len(names) + 1.0))
    ax.barh(range(len(names)), vals, xerr=errs, color=colors, capsize=2)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(min(vals) - 0.08, max(vals) + 0.03)
    ax.set_xlabel("test macro AUC")
    save(fig, "fig_headline")


# ---------------------------------------------------------------- tables
def latex_table(rows, caption, label, cols):
    lines = [r"\begin{table}[t]", r"\centering", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", r"\begin{tabular}{" + "l" + "c" * (len(cols) - 1) + "}",
             r"\toprule", " & ".join(cols) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def make_tables(stats):
    rows = []
    for r in stats["ranked"]:
        rows.append([r["name"].replace("_", r"\_"),
                     f"{r['mean']:.4f}", f"{r['std']:.4f}", str(r["n_seeds"])])
    (TAB / "tab_headline.tex").write_text(latex_table(
        rows, "Macro AUC on the held-out PTB-XL test fold (mean $\\pm$ s.d. over seeds).",
        "tab:headline", ["Configuration", "AUC", "s.d.", "seeds"]))
    print("wrote tab_headline.tex", flush=True)


if __name__ == "__main__":
    docs = {n: load(n) for n in ("scaling.json", "data_efficiency.json",
                                "missing_leads.json", "ecg_noise.json",
                                "quantum_noise.json", "ablation.json",
                                "statistics.json", "quantum_benchmark.json")}
    made = []
    if docs["scaling.json"]:
        fig_scaling(docs["scaling.json"]); fig_qubit_curve(docs["scaling.json"])
        made += ["scaling", "qubit_curve"]
    if docs["data_efficiency.json"]:
        fig_data_efficiency(docs["data_efficiency.json"]); made.append("data_efficiency")
    if docs["missing_leads.json"]:
        fig_missing(docs["missing_leads.json"]); made.append("missing_leads")
    if docs["ecg_noise.json"]:
        fig_noise(docs["ecg_noise.json"]); made.append("ecg_noise")
    if docs["quantum_noise.json"]:
        fig_quantum_noise(docs["quantum_noise.json"]); made.append("quantum_noise")
    if docs["ablation.json"]:
        fig_ablation(docs["ablation.json"]); made.append("ablation")
    if docs["quantum_benchmark.json"]:
        fig_barren(docs["quantum_benchmark.json"]); made.append("barren_plateau")
    if docs["statistics.json"]:
        fig_headline(docs["statistics.json"], None)
        make_tables(docs["statistics.json"]); made.append("headline")
    print("figures/tables produced:", made)
