"""LA-HQNN stage 04 — handcrafted lead features + shallow baselines.

Produces a reusable 252-dim feature cache and four non-deep baselines
(logistic regression, random forest, histogram gradient boosting, MLP).
"""
import sys
import time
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
from lahqnn.features import extract, names
from lahqnn.harness import prepare, split_indices, take, write_json
from lahqnn.metrics import aggregate_seeds, evaluate

CONFIG = {"stage": "04_lead_feature_extraction", "seeds": [0, 1, 2, 3, 4],
          "limit": None, "time_budget_min": 420, "rf_trees": 200}
OUT = Path("/kaggle/working")


def main():
    X, y, meta = prepare(limit=CONFIG["limit"])
    idx = split_indices(meta)
    feat_path = OUT / "features.npz"
    if feat_path.exists():
        F = np.load(feat_path)["F"]
        print("feature cache hit", F.shape, flush=True)
    else:
        t0 = time.time()
        F = np.empty((len(X), 12 * 21), np.float32)
        step = 500
        for s in range(0, len(X), step):
            F[s:s + step] = extract(np.asarray(X[s:s + step], dtype=np.float32))
            if s % 5000 == 0:
                print(f"  features {s}/{len(X)} ({time.time()-t0:.0f}s)", flush=True)
        np.savez_compressed(feat_path, F=F, names=np.array(names()))
        print(f"features {F.shape} in {time.time()-t0:.0f}s", flush=True)

    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    tr, va, te = idx["train"], idx["val"], idx["test"]
    scaler = StandardScaler().fit(F[tr])
    Fs = scaler.transform(F).astype(np.float32)

    def fit(name, seed):
        if name == "logreg":
            clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
        elif name == "rf":
            clf = RandomForestClassifier(n_estimators=CONFIG["rf_trees"], min_samples_leaf=3,
                                         n_jobs=-1, random_state=seed)
        elif name == "hgb":
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                 random_state=seed)
        elif name == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-4,
                                learning_rate_init=1e-3, max_iter=120, random_state=seed)
        else:
            raise KeyError(name)
        # multi-label: fit one binary model per superclass
        probs = np.zeros((len(F), 5), np.float32)
        for c in range(5):
            clf.fit(Fs[tr], y[tr, c])
            probs[:, c] = clf.predict_proba(Fs)[:, 1]
        return probs

    results = {}
    import time as _time
    t_start = _time.time()
    for name in ("logreg", "rf", "hgb", "mlp"):
        if (_time.time() - t_start) / 60 > CONFIG["time_budget_min"]:
            print(f"time budget reached; skipping {name}", flush=True)
            continue
        per_seed, preds = [], {}
        for seed in CONFIG["seeds"]:
            t0 = time.time()
            probs = fit(name, seed)
            m = evaluate(y[te], probs[te])
            np.savez(OUT / f"pred_feat_{name}_s{seed}.npz", prob=probs[te], y=y[te])
            per_seed.append({"macro_auc": m["macro_auc"], "macro_f1": m["macro_f1"],
                             "seconds": round(time.time() - t0, 1)})
            preds[seed] = m["macro_auc"]
            print(f"{name} s{seed}: test AUC {m['macro_auc']:.4f} "
                  f"({per_seed[-1]['seconds']:.0f}s)", flush=True)
        results[name] = {"macro_auc_test": aggregate_seeds(per_seed), "runs": per_seed}

    write_json(OUT / "feature_baselines.json", {
        "config": CONFIG, "feature_dim": int(F.shape[1]),
        "feature_names": names(), "results": results,
        "preprocessing": "bandpass 0.5-40Hz + per-lead z-score, scaler fit on train folds",
    })
    for name, r in results.items():
        a = r["macro_auc_test"]["macro_auc"]
        print(f"{name:8s} AUC {a['mean']:.4f} +/- {a['std']:.4f}")


if __name__ == "__main__":
    main()
