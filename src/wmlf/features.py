"""Feature engineering.

All features at date t are functions of data observable at the close of t.
Scale-dependent quantities are divided by the ex-ante volatility ``sigma_t`` so
that the same feature means the same thing in 2003 and in 2008.

Feature sets
------------
classic          momentum, volatility regime, range, trend distance, drawdown,
                 volume and VIX / variance-risk-premium features.
classic+wavelet  classic + causal wavelet features (trailing-window transforms).
leaky_wavelet    classic + the same wavelet features computed on the *full
                 sample* in one pass. A deliberately wrong diagnostic: it
                 measures how much a non-causal transform inflates OOS results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import wavelets as wv
from .config import Config

ANN = 252


def ewm_vol(log_returns: pd.Series, span: int) -> pd.Series:
    """Ex-ante daily volatility (EWMA std), observable at the close of t."""
    return log_returns.ewm(span=span, min_periods=span).std()


def classic_features(df: pd.DataFrame, vix: pd.Series | None, cfg: Config) -> pd.DataFrame:
    logp = np.log(df["close"])
    r = logp.diff()
    sigma = ewm_vol(r, cfg.vol_span)
    f = pd.DataFrame(index=df.index)

    for k in (1, 5, 21, 63, 252):
        f[f"mom_{k}"] = (logp - logp.shift(k)) / (sigma * np.sqrt(k))
    f["vol_level"] = np.log(sigma * np.sqrt(ANN))
    f["vol_ratio_20_100"] = np.log(r.rolling(20).std() / r.rolling(100).std())
    hl = np.log(df["high"] / df["low"])
    parkinson = np.sqrt((hl**2).rolling(20).mean() / (4.0 * np.log(2.0)))
    f["range_vs_close_vol"] = np.log(parkinson / r.rolling(20).std())
    f["ma200_gap"] = (logp - logp.rolling(200).mean()) / (sigma * np.sqrt(200))
    f["drawdown_252"] = (logp - logp.rolling(252).max()) / (sigma * np.sqrt(252))
    # a zero-volume print is a data error (2 days in the Nasdaq file); carry the
    # previous day's volume forward (causal) instead of blanking 63 rows
    lv = np.log(df["volume"].replace(0, np.nan)).ffill(limit=1)
    f["volume_z"] = (lv - lv.rolling(63).mean()) / lv.rolling(63).std()

    if vix is not None:
        v = vix.reindex(df.index).ffill(limit=3)
        lvix = np.log(v)
        f["vix_z"] = (lvix - lvix.rolling(252).mean()) / lvix.rolling(252).std()
        f["vix_chg_5"] = lvix - lvix.shift(5)
        realised = r.rolling(21).std() * np.sqrt(ANN)
        f["vrp"] = np.log(v / 100.0) - np.log(realised)
    return f


def _wavelet_block(
    logp: pd.Series,
    r: pd.Series,
    sigma: pd.Series,
    denoised: np.ndarray,
    mra_last: np.ndarray,
    spectrum: np.ndarray,
    noise_ratio: np.ndarray,
    cfg: Config,
) -> pd.DataFrame:
    idx = logp.index
    f = pd.DataFrame(index=idx)
    den = pd.Series(denoised, index=idx)
    f["wv_trend_dev"] = (logp - den) / sigma
    f["wv_trend_slope_5"] = (den - den.shift(5)) / (sigma * np.sqrt(5))
    # MRA components [A_J, D_J..D_1] -> D_1 (2-4 days) .. D_J (2^J-2^{J+1} days)
    for j in range(1, cfg.mra_levels + 1):
        col = cfg.mra_levels + 1 - j
        f[f"wv_mra_d{j}"] = mra_last[:, col] / (sigma * np.sqrt(2.0**j))
    for j in range(1, cfg.spectrum_levels + 1):
        f[f"wv_spec_d{j}"] = spectrum[:, j - 1]
    f["wv_noise_ratio"] = noise_ratio
    return f


def wavelet_features(df: pd.DataFrame, cfg: Config, causal: bool = True) -> pd.DataFrame:
    logp = np.log(df["close"])
    r = logp.diff()
    sigma = ewm_vol(r, cfg.vol_span)
    x = logp.to_numpy()
    rv = r.fillna(0.0).to_numpy()
    kw = dict(wavelet=cfg.wavelet, level=cfg.denoise_levels, threshold=cfg.threshold,
              mode=cfg.extension_mode)

    # the spectrum and noise ratio are rolling statistics in both variants; the
    # leakage lives in the two-sided smoothers (denoising and MRA)
    spectrum = wv.causal_spectrum(rv, cfg.window, cfg.wavelet, cfg.spectrum_levels)
    noise = wv.causal_noise_ratio(rv, cfg.window, cfg.wavelet)
    if causal:
        den = wv.causal_denoise(x, cfg.window, **kw)
        mra_last = wv.causal_mra_last(x, cfg.window, cfg.wavelet, cfg.mra_levels, cfg.extension_mode)
    else:
        den = wv.wavelet_denoise(x, **kw)
        mra_last = wv.mra(x, cfg.wavelet, cfg.mra_levels, cfg.extension_mode).T
        warm = np.arange(len(x)) < cfg.window - 1  # same warm-up as the causal set
        den[warm] = np.nan
        mra_last[warm] = np.nan
    return _wavelet_block(logp, r, sigma, den, mra_last, spectrum, noise, cfg)


def build_feature_sets(df: pd.DataFrame, vix: pd.Series | None, cfg: Config) -> dict[str, pd.DataFrame]:
    classic = classic_features(df, vix, cfg)
    causal = wavelet_features(df, cfg, causal=True)
    leaky = wavelet_features(df, cfg, causal=False)
    sets = {
        "classic": classic,
        "classic+wavelet": classic.join(causal),
        "leaky_wavelet": classic.join(leaky),
    }
    return {k: v for k, v in sets.items() if k in cfg.feature_sets}
