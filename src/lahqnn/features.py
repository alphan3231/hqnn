"""Handcrafted per-lead features for the feature-based baselines."""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.signal import find_peaks, welch

from . import SAMPLING_RATE, SEQ_LEN

BANDS = [(0.5, 4.0), (4.0, 8.0), (8.0, 16.0), (16.0, 40.0)]
FEATURE_NAMES = None


def _lead_features(x: np.ndarray) -> np.ndarray:
    """x: (1000,) cleaned lead signal."""
    feats = [
        x.mean(), x.std(), x.min(), x.max(), np.ptp(x),
        float(stats.skew(x)), float(stats.kurtosis(x)),
        float(np.sqrt(np.mean(x**2))),
        float(np.mean(np.abs(np.diff(x)))),
        float(np.sum(np.diff(np.sign(x)) != 0) / (SEQ_LEN / SAMPLING_RATE)),
    ]
    # R-peak / rhythm proxies (lead signal is z-scored, threshold at 1.2 sd)
    peaks, props = find_peaks(x, height=1.2, distance=int(0.25 * SAMPLING_RATE))
    feats.append(float(len(peaks)))
    rr = np.diff(peaks) / SAMPLING_RATE
    feats += [
        float(rr.mean()) if rr.size else 0.0,
        float(rr.std()) if rr.size else 0.0,
        float(np.median(props["peak_heights"])) if len(peaks) else 0.0,
    ]
    # spectral content
    f, pxx = welch(x, fs=SAMPLING_RATE, nperseg=min(256, len(x)))
    total = pxx.sum() + 1e-12
    for lo, hi in BANDS:
        feats.append(float(pxx[(f >= lo) & (f < hi)].sum() / total))
    pn = pxx / total
    feats.append(float(-np.sum(pn * np.log(pn + 1e-12))))
    feats.append(float(f[np.argmax(pxx)]))
    # QRS-band energy ratio and skewness of envelope
    env = np.abs(x)
    feats.append(float(np.percentile(env, 99) / (env.mean() + 1e-9)))
    # A dead or perfectly constant lead makes moments undefined; keep features finite.
    return np.clip(np.nan_to_num(np.asarray(feats, np.float32), nan=0.0,
                                 posinf=0.0, neginf=0.0), -1e6, 1e6)


def extract(x: np.ndarray) -> np.ndarray:
    """x: (N, 12, L) -> (N, 12*F)."""
    n, leads, _ = x.shape
    out = np.empty((n, leads, _lead_features(x[0, 0]).size), np.float32)
    for i in range(n):
        for j in range(leads):
            out[i, j] = _lead_features(x[i, j])
    return out.reshape(n, -1)


def names(n_leads: int = 12) -> list[str]:
    base = [
        "mean", "std", "min", "max", "ptp", "skew", "kurt", "rms", "mad_diff",
        "zc_rate", "n_peaks", "rr_mean", "rr_std", "peak_amp",
        "pow_vlf", "pow_lf", "pow_mf", "pow_hf", "spec_entropy", "dom_freq",
        "env_crest",
    ]
    return [f"{lead}_{b}" for lead in range(n_leads) for b in base]
