"""Wavelet toolkit: DWT/IDWT denoising, MODWT variance spectrum, multi-resolution
analysis (MRA) and CWT scalograms, in a *causal* form usable for trading.

Why causality matters
---------------------
A DWT of the full price history uses filters that reach both backwards and
forwards in time. A denoised value at date ``t`` computed that way depends on
prices after ``t``: it "knows" where the trend turned. Features built like that
look excellent in a backtest and are useless live (see the leakage experiment in
the README).

Every causal function here works on a matrix of **trailing windows**: row ``i``
holds the ``window`` observations ending at date ``i``, the transform runs on
that row alone (boundary handled by symmetric extension of *past* data), and
only the value at the right edge is kept. That reproduces exactly what a model
would have seen in real time. The whole matrix goes to PyWavelets in one call
(``axis=-1``), so the rolling transform runs in C rather than a Python loop.
"""
from __future__ import annotations

import numpy as np
import pywt
from numpy.lib.stride_tricks import sliding_window_view

MAD_TO_SIGMA = 0.6744897501960817  # Phi^{-1}(0.75)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def trailing_windows(x: np.ndarray, window: int) -> np.ndarray:
    """``(n - window + 1, window)`` matrix; row i ends at x[i + window - 1]."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be 1-D")
    if len(x) < window:
        return np.empty((0, window))
    # materialise a writable copy: some PyWavelets builds reject read-only buffers
    return sliding_window_view(x, window).copy()


def align_to_series(values: np.ndarray, n: int, window: int) -> np.ndarray:
    """Place per-window results on the original time axis (NaN for warm-up)."""
    out = np.full((n,) + values.shape[1:], np.nan)
    out[window - 1 :] = values
    return out


def noise_sigma(finest_detail: np.ndarray) -> np.ndarray:
    """Donoho-Johnstone robust noise estimate from the finest detail band."""
    return np.median(np.abs(finest_detail), axis=-1) / MAD_TO_SIGMA


def soft_threshold(c: np.ndarray, thr: np.ndarray) -> np.ndarray:
    return np.sign(c) * np.maximum(np.abs(c) - thr, 0.0)


def check_level(n: int, wavelet: str, level: int) -> None:
    max_level = pywt.dwt_max_level(n, pywt.Wavelet(wavelet).dec_len)
    if level > max_level:
        raise ValueError(f"level {level} > max level {max_level} for length {n} and {wavelet}")


# ---------------------------------------------------------------------------
# DWT -> threshold -> IDWT
# ---------------------------------------------------------------------------
def wavelet_denoise(
    x: np.ndarray,
    wavelet: str = "db4",
    level: int = 4,
    threshold: str = "universal",
    mode: str = "symmetric",
) -> np.ndarray:
    """Denoise along the last axis (works on 1-D series or on window matrices).

    ``universal``: VisuShrink, thr = sigma * sqrt(2 log n), same for all levels.
    ``bayes``:     BayesShrink, thr_j = sigma^2 / sigma_xj per detail level.
    Approximation coefficients are never thresholded.
    """
    x = np.array(x, dtype=float)
    n = x.shape[-1]
    check_level(n, wavelet, level)
    coeffs = pywt.wavedec(x, wavelet, mode=mode, level=level, axis=-1)
    sigma = noise_sigma(coeffs[-1])[..., None]
    new = [coeffs[0]]
    for d in coeffs[1:]:
        if threshold == "universal":
            thr = sigma * np.sqrt(2.0 * np.log(n))
        elif threshold == "bayes":
            var_y = np.mean(d**2, axis=-1, keepdims=True)
            sigma_x = np.sqrt(np.maximum(var_y - sigma**2, 1e-24))
            thr = sigma**2 / sigma_x
        else:
            raise ValueError(f"unknown threshold rule {threshold!r}")
        new.append(soft_threshold(d, thr))
    rec = pywt.waverec(new, wavelet, mode=mode, axis=-1)
    return rec[..., :n]


def causal_denoise(x: np.ndarray, window: int, **kw) -> np.ndarray:
    """Real-time denoised estimate: value at t uses x[t-window+1 .. t] only."""
    w = trailing_windows(x, window)
    last = wavelet_denoise(w, **kw)[:, -1] if len(w) else np.empty(0)
    return align_to_series(last, len(x), window)


# ---------------------------------------------------------------------------
# MODWT (stationary / undecimated) variance spectrum
# ---------------------------------------------------------------------------
def modwt_energy(x: np.ndarray, wavelet: str = "db4", level: int = 5) -> np.ndarray:
    """Energy of each MODWT detail level, finest first: shape (..., level).

    With ``norm=True`` and an orthogonal wavelet the SWT is energy-preserving,
    so these are proper wavelet-variance estimates per scale (2^j .. 2^{j+1} days).
    """
    x = np.array(x, dtype=float)
    n = x.shape[-1]
    if n % (2**level):
        raise ValueError(f"SWT needs length divisible by 2**level ({2**level}); got {n}")
    coeffs = pywt.swt(x, wavelet, level=level, trim_approx=True, norm=True, axis=-1)
    details = coeffs[1:][::-1]  # pywt order is [cA_J, cD_J, ..., cD_1] -> finest first
    return np.stack([np.sum(d**2, axis=-1) for d in details], axis=-1)


def white_noise_log_ratio(energy: np.ndarray) -> np.ndarray:
    """log(E_j / E_j^{white}). For white noise the share of variance at level j
    is 2^-j; >0 at coarse scales means persistent (trending) returns, <0 means
    mean reversion at that horizon."""
    level = energy.shape[-1]
    total = energy.sum(axis=-1, keepdims=True)
    expected = 2.0 ** -np.arange(1, level + 1)
    expected = expected / expected.sum()
    return np.log((energy / np.maximum(total, 1e-300)) / expected)


def causal_spectrum(returns: np.ndarray, window: int, wavelet: str, level: int) -> np.ndarray:
    w = trailing_windows(returns, window)
    if not len(w):
        return np.full((len(returns), level), np.nan)
    w = w - w.mean(axis=-1, keepdims=True)
    return align_to_series(white_noise_log_ratio(modwt_energy(w, wavelet, level)), len(returns), window)


# ---------------------------------------------------------------------------
# Multi-resolution analysis
# ---------------------------------------------------------------------------
def mra(x: np.ndarray, wavelet: str = "db4", level: int = 5, mode: str = "symmetric") -> np.ndarray:
    """Additive DWT multi-resolution decomposition along the last axis.

    Returns shape (level + 1, ..., n): [A_J, D_J, ..., D_1]. The components sum
    back to ``x`` exactly (perfect reconstruction, tested).
    """
    x = np.array(x, dtype=float)
    check_level(x.shape[-1], wavelet, level)
    comps = pywt.mra(x, wavelet, level=level, axis=-1, transform="dwt", mode=mode)
    return np.stack(comps, axis=0)


def causal_mra_last(x: np.ndarray, window: int, wavelet: str, level: int, mode: str) -> np.ndarray:
    """Right-edge value of each MRA component, computed on trailing windows.
    Shape (n, level + 1) ordered [A_J, D_J, ..., D_1]."""
    w = trailing_windows(x, window)
    if not len(w):
        return np.full((len(x), level + 1), np.nan)
    comps = mra(w, wavelet, level, mode)[..., -1].T  # (n_windows, level+1)
    return align_to_series(comps, len(x), window)


def causal_noise_ratio(returns: np.ndarray, window: int, wavelet: str) -> np.ndarray:
    """Robust (MAD) finest-scale noise / sample std: drops below 1 when variance
    is concentrated in a few large moves (jumps, crash days)."""
    w = trailing_windows(returns, window)
    if not len(w):
        return np.full(len(returns), np.nan)
    _, d1 = pywt.dwt(w, wavelet, mode="symmetric", axis=-1)
    ratio = noise_sigma(d1) / np.maximum(w.std(axis=-1), 1e-12)
    return align_to_series(ratio, len(returns), window)


# ---------------------------------------------------------------------------
# CWT (analysis / figures only: two-sided by construction)
# ---------------------------------------------------------------------------
def cwt_scalogram(
    x: np.ndarray,
    periods: np.ndarray,
    wavelet: str = "cmor1.5-1.0",
    dt: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous wavelet power |W(s, t)|^2 at the requested periods (in samples),
    normalised by the series variance, and the cone-of-influence in periods."""
    x = np.array(x, dtype=float)
    x = (x - x.mean()) / x.std()
    fc = pywt.central_frequency(wavelet)
    scales = fc * periods / dt
    coef, _ = pywt.cwt(x, scales, wavelet, sampling_period=dt, method="fft")
    power = np.abs(coef) ** 2
    # e-folding time of a complex Morlet: sqrt(2) * scale (in samples); COI
    # expressed as the largest period free of edge effects at each date.
    n = len(x)
    edge = np.minimum(np.arange(n), np.arange(n)[::-1]) + 1
    coi_period = edge / (np.sqrt(2.0) * fc)
    return power, coi_period
