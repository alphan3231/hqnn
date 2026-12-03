"""LA-HQNN stage 13 — statistical analysis.

Aggregates every completed stage, builds the manuscript tables, and runs paired
tests across seeds (Wilcoxon signed-rank) with Holm-Bonferroni correction plus
bootstrap confidence intervals from the saved test predictions.
"""
import glob
import json
import sys
from itertools import combinations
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
from lahqnn.harness import artifacts_root, write_json
from lahqnn.metrics import bootstrap_ci, evaluate

import os

ART = Path(os.environ.get("LAHQNN_ART") or artifacts_root())
OUT = Path(os.environ.get("LAHQNN_OUT") or "/kaggle/working")


def load_json(name, fallback=None):
    for base in (ART, OUT, Path(fallback or "")):
        p = base / name
        if p.exists():
            return json.loads(p.read_text())
    return None


def collect_runs(doc, path=()):
    """Yield (name, runs) from any nested result document holding macro_auc_test."""
    if isinstance(doc, dict):
        if "macro_auc_test" in doc and "runs" in doc:
            yield "_".join(map(str, path)), doc["runs"]
            return
        for k, v in doc.items():
            yield from collect_runs(v, (*path, k))


def aucs(runs):
    return np.array([r["test"]["macro_auc"] for r in runs if "test" in r])


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj


def main():
    from scipy.stats import wilcoxon

    sources = {
        "baselines": load_json("baselines.json"),
        "feature_baselines": load_json("feature_baselines.json"),
        "quantum_training": load_json("quantum_training.json"),
        "joint_training": load_json("joint_training.json"),
        "scaling": load_json("scaling.json"),
        "data_efficiency": load_json("data_efficiency.json"),
        "missing_leads": load_json("missing_leads.json"),
        "ecg_noise": load_json("ecg_noise.json"),
        "quantum_noise": load_json("quantum_noise.json"),
        "ablation": load_json("ablation.json"),
        "quantum_benchmark": load_json("quantum_benchmark.json"),
    }
    present = {k: v for k, v in sources.items() if v is not None}
    print("stages present:", sorted(present))

    # ---- headline table: every named configuration with its seed-level AUCs
    table = {}
    for stage, doc in present.items():
        for name, runs in collect_runs(doc):
            a = aucs(runs)
            if a.size:
                table[f"{stage}/{name}"] = {
                    "n_seeds": int(a.size), "mean": float(a.mean()),
                    "std": float(a.std()), "values": a.tolist(),
                }
    ranked = sorted(table.items(), key=lambda kv: -kv[1]["mean"])
    print("\n=== headline (macro AUC, test) ===")
    for name, s in ranked[:25]:
        print(f"{name:55s} {s['mean']:.4f} +/- {s['std']:.4f} (n={s['n_seeds']})")

    # ---- planned comparisons (paired across seeds)
    def find(pattern):
        hits = [k for k in table if pattern in k]
        return hits[0] if hits else None

    q = find("quantum_training/results_quantum_q6_d2_ring")
    c = find("quantum_training/results_classical_q6")
    jq = find("joint_training/results_joint_quantum_q6")
    jc = find("joint_training/results_joint_classical_q6")
    comparisons = []
    for a_name, b_name, label in ((q, c, "frozen: quantum vs classical readout"),
                                 (jq, jc, "joint: quantum vs classical readout")):
        if not a_name or not b_name:
            continue
        a = np.array(table[a_name]["values"])
        b = np.array(table[b_name]["values"])
        k = min(len(a), len(b))
        try:
            stat, p = wilcoxon(a[:k], b[:k])
        except Exception:
            stat, p = float("nan"), 1.0
        comparisons.append({"comparison": label, "a": a_name, "b": b_name,
                            "mean_a": float(a.mean()), "mean_b": float(b.mean()),
                            "delta": float(a.mean() - b.mean()),
                            "wilcoxon_stat": float(stat), "p_raw": float(p)})
    if comparisons:
        adj = holm([x["p_raw"] for x in comparisons])
        for x, p in zip(comparisons, adj):
            x["p_holm"] = float(p)
            x["significant"] = bool(p < 0.05)

    # ---- paired record-level comparison between two models on the same test set
    def load_pred(stem):
        for base in (ART, OUT):
            f = base / f"pred_{stem}.npz"
            if f.exists():
                d = np.load(f)
                return d["y"], d["prob"]
        return None

    def paired_bootstrap(a_stem, b_stem, n_boot=2000, seed=0):
        pa, pb = load_pred(a_stem), load_pred(b_stem)
        if not pa or not pb:
            return None
        ya, pra = pa
        yb, prb = pb
        if ya.shape != yb.shape:
            return None
        rng = np.random.default_rng(seed)
        n = len(ya)
        base = evaluate(ya, pra)["macro_auc"] - evaluate(yb, prb)["macro_auc"]
        diffs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            ma = evaluate(ya[idx], pra[idx])["macro_auc"]
            mb = evaluate(yb[idx], prb[idx])["macro_auc"]
            if not (np.isnan(ma) or np.isnan(mb)):
                diffs.append(ma - mb)
        diffs = np.asarray(diffs)
        return {"delta": float(base), "n_test": int(n),
                "ci95": [float(np.quantile(diffs, 0.025)),
                         float(np.quantile(diffs, 0.975))],
                "p_two_sided": float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))}

    pairs = []
    for a_stem, b_stem, label in (
        ("quantum_q6_d2_ring_s0", "gru_s0", "LA-HQNN quantum vs bi-GRU (seed 0)"),
        ("classical_q6_s0", "gru_s0", "classical control vs bi-GRU (seed 0)"),
        ("quantum_q6_d2_ring_s0", "classical_q6_s0", "quantum vs classical readout (seed 0)"),
    ):
        r = paired_bootstrap(a_stem, b_stem)
        if r:
            pairs.append({"comparison": label, **r})

    # ---- bootstrap CI for each config that has promoted predictions
    cis = {}
    # Bootstrapping every prediction file would dominate the runtime; the CI is
    # reported for the headline configurations only.
    CI_PREFIXES = ("quantum_q6_d2_ring", "classical_q6", "gru_", "cnn_",
                   "joint_quantum", "joint_classical")
    all_pred = (sorted(glob.glob(str(ART / "pred_*.npz")))
                + sorted(glob.glob(str(OUT / "pred_*.npz"))))
    pred_files = [f for f in all_pred
                  if Path(f).stem.replace("pred_", "").startswith(CI_PREFIXES)]
    for f in pred_files:
        try:
            d = np.load(f)
            lo, hi = bootstrap_ci(d["y"], d["prob"])
            cis[Path(f).stem.replace("pred_", "")] = {"ci95": [lo, hi]}
        except Exception:
            continue

    write_json(OUT / "statistics.json", {
        "stages_present": sorted(present),
        "headline": table,
        "ranked": [{"name": n, **s} for n, s in ranked],
        "comparisons": comparisons,
        "paired_record_bootstrap": pairs,
        "bootstrap_cis": cis,
        "method": {
            "test": "Wilcoxon signed-rank across seeds",
            "correction": "Holm-Bonferroni",
            "ci": "percentile bootstrap over test records, 1000 resamples",
        },
    })
    print(f"\n{len(table)} configurations, {len(cis)} bootstrap CIs, "
          f"{len(comparisons)} planned comparisons")


if __name__ == "__main__":
    main()
