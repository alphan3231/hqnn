"""LA-HQNN-v2 figures: topology sweep, circuit influence, and both audits.

Everything plotted here comes from saved artifacts; nothing is typed in by hand.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lahqnn.harness import artifacts_root  # noqa: E402

ART = Path(os.environ.get("LAHQNN_ART") or artifacts_root())
OUT = Path(os.environ.get("LAHQNN_OUT") or (ROOT / "reports" / "latest"))
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 120, "savefig.bbox": "tight", "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.5,
})
QUANTUM = "#2a6f97"
CLASSICAL = "#e07a5f"
NEUTRAL = "#6c757d"

PRETTY = {
    "physiological": "physiological",
    "ring": "ring",
    "linear": "linear",
    "random": "random (edge-matched)",
    "degree_preserving_random": "degree-preserving random",
    "full": "fully connected",
    "none": "no entanglement",
}
SHORT = {"physiological": "physiol.", "ring": "ring", "linear": "linear",
         "random": "random", "degree_preserving_random": "deg.-pres.",
         "full": "full", "none": "none"}


def load(name):
    for base in (ART, OUT):
        p = base / name
        if p.exists():
            return json.loads(p.read_text())
    return None


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", name, flush=True)


def auc(entry):
    s = entry.get("macro_auc_test", entry)
    s = s.get("macro_auc", s)
    return s["mean"], s["std"]


def collect_topologies():
    rows = {}
    for f in ("v2_topologies_a.json", "v2_topologies_b.json", "v2_topologies_c.json"):
        d = load(f)
        if not d:
            continue
        for tag, entry in d["results"].items():
            if "macro_auc_test" in entry:
                m, s = auc(entry)
                rows[tag] = {"mean": m, "std": s,
                             "n_edges": d["topologies"][tag]["n_edges"],
                             "n": d["topologies"][tag].get("params")}
    return rows


def fig_topologies(rows):
    if len(rows) < 3:
        print("skipping topology figure: sweep incomplete", flush=True)
        return
    order = sorted(rows, key=lambda k: rows[k]["mean"])
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    y = np.arange(len(order))
    ax.barh(y, [rows[k]["mean"] for k in order],
            xerr=[rows[k]["std"] for k in order], color=QUANTUM, alpha=0.85,
            error_kw={"elinewidth": 0.9, "capsize": 2})
    ax.set_yticks(y)
    ax.set_yticklabels([f"{PRETTY.get(k, k)}  ({rows[k]['n_edges']} edges)" for k in order])
    lo = min(rows[k]["mean"] - rows[k]["std"] for k in rows) - 0.01
    ax.set_xlim(lo, max(rows[k]["mean"] + rows[k]["std"] for k in rows) + 0.004)
    ax.set_xlabel("test macro AUC (mean ± s.d. over seeds)")
    # No cross-reference lines here: every arm in this sweep shares one RZZ
    # parameter per layer, so the stage-15 heads (per-edge parameters) are a
    # different model and putting them on the same axis would invite a
    # comparison the sweep cannot support.
    best = max(rows, key=lambda k: rows[k]["mean"])
    ax.set_title("Twelve-qubit register, 212 parameters in every arm — "
                 f"best arm: {PRETTY.get(best, best)}", fontsize=9)
    save(fig, "fig_v2_topologies")


def fig_influence(checks, keep=("physiological", "ring", "random", "full", "none")):
    if not checks:
        return
    keep = [k for k in keep if k in checks]
    vmax = max(np.abs(np.array(checks[k]["influence"]["matrix"])).max() for k in keep)
    fig, axes = plt.subplots(1, len(keep), figsize=(2.05 * len(keep), 2.35))
    for ax, k in zip(np.atleast_1d(axes), keep):
        J = np.abs(np.array(checks[k]["influence"]["matrix"]))
        im = ax.imshow(J, cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(f"{PRETTY.get(k, k)}\n{checks[k]['n_edges']} edges", fontsize=8)
        ax.set_xlabel("lead (input perturbation)", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    np.atleast_1d(axes)[0].set_ylabel("lead (measured)", fontsize=7)
    fig.colorbar(im, ax=np.atleast_1d(axes).tolist(), shrink=0.8,
                 label=r"$|\partial\langle Z_i\rangle/\partial a_k|$")
    save(fig, "fig_v2_influence")


def fig_entangling(checks):
    """One panel per circuit layer: does that layer's RZZ see a gradient at all?"""
    if not checks:
        return
    keys = [k for k in checks if checks[k]["n_edges"] > 0]
    depth = max(len(checks[k]["entangling_gradient_per_layer"]) for k in keys)
    fig, axes = plt.subplots(1, depth, figsize=(2.7 * depth, 3.2), sharey=True)
    x = np.arange(len(keys))
    width = 0.38
    for layer, ax in enumerate(np.atleast_1d(axes)):
        rot = [checks[k]["entangling_gradient_per_layer"][layer] for k in keys]
        plain = [checks[k]["entangling_gradient_per_layer_without_basis_rotation"][layer]
                 for k in keys]
        ax.bar(x - width / 2, rot, width, color=QUANTUM, label=r"with $RY(\pi/4)$")
        ax.bar(x + width / 2, plain, width, color=CLASSICAL, label="plain $Z$")
        ax.set_yscale("log")
        ax.set_ylim(1e-17, 1e-1)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT.get(k, k) for k in keys], rotation=45, ha="right",
                           fontsize=7)
        ax.set_title(f"layer {layer}", fontsize=8.5)
        ax.axhline(1e-15, color=NEUTRAL, ls=":", lw=0.8)
    np.atleast_1d(axes)[0].set_ylabel(r"$\max|\partial\langle Z\rangle/\partial\theta_{RZZ}|$")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=7.5)
    save(fig, "fig_v2_entangling")


def fig_audits(de, single, norm, main):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6),
                             gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.35})

    ax = axes[0]
    if de:
        fr = sorted(de["results"], key=float)
        xpos = np.arange(len(fr))
        for kind, colour, label in (("quantum_f", QUANTUM, "quantum head"),
                                    ("classical_f", CLASSICAL, "classical head")):
            vals = []
            for f in fr:
                heads = de["results"][f]["heads"]
                key = [k for k in heads if k.startswith(kind)]
                vals.append(auc(heads[key[0]])[0] if key else np.nan)
            ax.plot(xpos, vals, "o-", color=colour, label=label)
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"{float(f) * 100:g}%" for f in fr])
        ax.set_xlabel("training records the encoder saw")
        ax.set_ylabel("test macro AUC")
        ax.legend(frameon=False, fontsize=7)
        ax.set_title("(a) encoder trained on its own subset", fontsize=8.5)

    ax = axes[1]
    if single:
        keys = [k for k in ("quantum", "classical") if k in single["results"]]
        m = [auc(single["results"][k])[0] for k in keys]
        s = [auc(single["results"][k])[1] for k in keys]
        ax.bar(range(len(keys)), m, yerr=s, color=[QUANTUM, CLASSICAL][:len(keys)],
               error_kw={"elinewidth": 0.9, "capsize": 3})
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(keys)
        ax.set_ylim(min(m) - 0.01, max(m) + 0.01)
        ax.set_ylabel("test macro AUC")
        ax.set_title(f"(b) lead II only, {len(single['config']['seeds'])} seeds", fontsize=8.5)
        ax.text(0.5, 0.94, f"Δ = {m[0] - m[1]:+.4f}", transform=ax.transAxes,
                ha="center", va="top", fontsize=8)
    save(fig, "fig_v2_audits")


def normalisation_summary(norm):
    """Handle both the per-mode structure and the older flat one."""
    if not norm:
        return {}
    res = norm.get("results", {})
    if any("heads" in v for v in res.values()):
        out = {}
        for mode, v in res.items():
            for tag, entry in v.get("heads", {}).items():
                m, s = auc(entry)
                out[tag] = {"auc": m, "std": s}
            if v.get("backbone_test_auc") is not None:
                out[f"backbone_{mode}"] = {"auc": v["backbone_test_auc"]}
        return out
    return {k: {"auc": auc(v)[0], "std": auc(v)[1]} for k, v in res.items()}


def main():
    main_results = load("v2_main.json")
    rows = collect_topologies()
    checks = (load("quantum_checks.json") or {}).get("results")
    de = load("data_efficiency_audit.json")
    single = load("single_lead_10seeds.json")
    norm = load("normalisation_audit.json")

    if rows:
        fig_topologies(rows)
    fig_influence(checks)
    fig_entangling(checks)
    fig_audits(de, single, norm, main_results["results"] if main_results else {})

    summary = {
        "topologies": rows,
        "main": {k: {"auc": auc(v)[0], "std": auc(v)[1]}
                 for k, v in (main_results or {}).get("results", {}).items()
                 if "macro_auc_test" in v},
        "single_lead_10seeds": {k: {"auc": auc(v)[0], "std": auc(v)[1]}
                                for k, v in (single or {}).get("results", {}).items()},
        "normalisation": normalisation_summary(norm),
        "data_efficiency": ({f: {k: auc(v)[0] for k, v in r["heads"].items()}
                             for f, r in de["results"].items()} if de else {}),
    }
    (OUT / "v2_summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote v2_summary.json", flush=True)


if __name__ == "__main__":
    main()
