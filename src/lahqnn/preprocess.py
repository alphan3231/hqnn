"""Signal preprocessing and perturbation operators.

All operators work on float32 arrays shaped (..., 12, 1000) so they can be
applied per-example or in bulk without changing the lead axis order.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import SAMPLING_RATE

HIGHPASS = 0.5
LOWPASS = 40.0
ORDER = 4


def _bandpass_sos():
    nyq = SAMPLING_RATE / 2
    return signal.butter(
        ORDER, [HIGHPASS / nyq, LOWPASS / nyq], btype="bandpass", output="sos"
    )


_SOS = None


def bandpass(x: np.ndarray) -> np.ndarray:
    global _SOS
    if _SOS is None:
        _SOS = _bandpass_sos()
    return signal.sosfiltfilt(_SOS, x, axis=-1).astype(np.float32)


def zscore(x: np.ndarray) -> np.ndarray:
    """Per-lead standardisation (one mean/std per lead)."""
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True) + 1e-8
    return ((x - mu) / sd).astype(np.float32)


def zscore_record(x: np.ndarray) -> np.ndarray:
    """Per-record standardisation: keeps relative lead amplitudes.

    Per-lead z-scoring erases the voltage ratio between leads, which is exactly
    what limb-lead and precordial amplitude criteria rely on. This variant keeps
    it, at the cost of leaving baseline scale in the signal.
    """
    mu = x.mean(axis=(-2, -1), keepdims=True)
    sd = x.std(axis=(-2, -1), keepdims=True) + 1e-8
    return ((x - mu) / sd).astype(np.float32)


def clean(x: np.ndarray, mode: str = "lead") -> np.ndarray:
    """Bandpass + standardisation. mode: 'lead' (default) or 'record'."""
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    y = bandpass(x)
    if mode == "record":
        return zscore_record(y)
    if mode != "lead":
        raise ValueError(f"unknown normalisation mode {mode!r}")
    return zscore(y)


# ---------------------------------------------------------------- perturbations
def add_baseline_wander(x: np.ndarray, amp: float, rng: np.random.Generator) -> np.ndarray:
    n = x.shape[-1]
    t = np.arange(n) / SAMPLING_RATE
    freq = rng.uniform(0.05, 0.5, size=x.shape[:-1] + (1,))
    phase = rng.uniform(0, 2 * np.pi, size=x.shape[:-1] + (1,))
    wander = amp * np.sin(2 * np.pi * freq * t + phase)
    return x + wander.astype(np.float32)


def add_powerline(x: np.ndarray, amp: float, freq: float, rng) -> np.ndarray:
    n = x.shape[-1]
    t = np.arange(n) / SAMPLING_RATE
    phase = rng.uniform(0, 2 * np.pi, size=x.shape[:-1] + (1,))
    return x + (amp * np.sin(2 * np.pi * freq * t + phase)).astype(np.float32)


def add_gaussian(x: np.ndarray, snr_db: float, rng) -> np.ndarray:
    power = np.mean(x**2, axis=-1, keepdims=True) + 1e-12
    noise_power = power / (10 ** (snr_db / 10))
    return x + rng.normal(0, 1, x.shape).astype(np.float32) * np.sqrt(noise_power)


def add_emg(x: np.ndarray, amp: float, rng) -> np.ndarray:
    noise = rng.normal(0, 1, x.shape).astype(np.float32)
    noise = bandpass(noise * 4.0)
    return x + amp * noise


def mask_leads(x: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Zero out dropped leads. keep: mask over the lead axis (12,); x is (..., 12, L)."""
    shape = (1,) * (x.ndim - 2) + (-1, 1)
    return (x * np.asarray(keep, np.float32).reshape(shape)).astype(np.float32)


NOISE_LEVELS = {
    "baseline_wander": [0.1, 0.3, 0.6],
    "powerline_50": [0.05, 0.15, 0.3],
    "gaussian_snr_db": [20.0, 10.0, 5.0],
    "emg": [0.05, 0.15, 0.3],
}
