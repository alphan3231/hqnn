"""Evaluation metrics with per-class and macro aggregation."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from . import SUPERCLASSES


def evaluate(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Multi-label metrics. Returns macro + per-class AUC and F1."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    per_class_auc = {}
    aucs = []
    for i, name in enumerate(SUPERCLASSES):
        col = y_true[:, i]
        if col.min() == col.max():  # class absent in split
            per_class_auc[name] = float("nan")
            continue
        a = roc_auc_score(col, y_prob[:, i])
        per_class_auc[name] = float(a)
        aucs.append(a)
    pred = (y_prob >= threshold).astype(int)
    return {
        "macro_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, pred, average="micro", zero_division=0)),
        "subset_accuracy": float(accuracy_score(y_true, pred)),
        "per_class_auc": per_class_auc,
    }


def bootstrap_ci(y_true, y_prob, metric="macro_auc", n_boot=1000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].sum(axis=0).min() == 0:
            continue
        m = evaluate(y_true[idx], y_prob[idx])
        vals.append(m[metric])
    vals = np.asarray(vals)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def patient_bootstrap_ci(y_true, y_prob, patients, metric="macro_auc", n_boot=2000,
                         alpha=0.05, seed=0):
    """Cluster bootstrap over patients.

    Records from one patient share acquisition conditions and are correlated;
    resampling records treats them as independent and understates the interval.
    Here whole patients are resampled with replacement.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    patients = np.asarray(patients)
    uniq = np.unique(patients)
    by_patient = {p: np.where(patients == p)[0] for p in uniq}
    rng = np.random.default_rng(seed)
    base = evaluate(y_true, y_prob)[metric]
    vals = []
    for _ in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_patient[p] for p in draw])
        if y_true[idx].sum(axis=0).min() == 0:
            continue
        m = evaluate(y_true[idx], y_prob[idx])[metric]
        if not np.isnan(m):
            vals.append(m)
    vals = np.asarray(vals)
    return {"point": float(base),
            "ci": [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))],
            "n_patients": int(len(uniq)), "n_boot": int(len(vals))}


def paired_patient_bootstrap(a, b, patients, n_boot=2000, alpha=0.05, seed=0):
    """Paired ΔAUC with patients (not records) as the resampling unit."""
    ya, pa = a
    yb, pb = b
    patients = np.asarray(patients)
    uniq = np.unique(patients)
    by_patient = {p: np.where(patients == p)[0] for p in uniq}
    rng = np.random.default_rng(seed)
    base = evaluate(ya, pa)["macro_auc"] - evaluate(yb, pb)["macro_auc"]
    diffs = []
    for _ in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_patient[p] for p in draw])
        if ya[idx].sum(axis=0).min() == 0:
            continue
        d = evaluate(ya[idx], pa[idx])["macro_auc"] - evaluate(yb[idx], pb[idx])["macro_auc"]
        if not np.isnan(d):
            diffs.append(d)
    diffs = np.asarray(diffs)
    return {"delta": float(base),
            "ci": [float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))],
            "p_two_sided": float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean())),
            "n_patients": int(len(uniq))}


def aggregate_seeds(results: list[dict]) -> dict:
    """mean +/- std across independent seeds for each scalar metric."""
    keys = [k for k, v in results[0].items() if isinstance(v, float)]
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in results], dtype=float)
        out[k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals)),
                  "n": int(np.sum(~np.isnan(vals))), "values": vals.tolist()}
    return out
