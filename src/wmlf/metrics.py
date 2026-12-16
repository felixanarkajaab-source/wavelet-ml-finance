"""Performance statistics and inference.

* Sharpe / Sortino / drawdown / Calmar / turnover
* Probabilistic Sharpe Ratio (Bailey & Lopez de Prado, 2012)
* Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014): PSR against the
  expected maximum Sharpe of N independent trials, correcting for selection.
* Stationary-bootstrap confidence intervals (Politis & Romano, 1994)
* Diebold-Mariano test with a Newey-West long-run variance, for comparing two
  forecasters on the same overlapping-label sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ANN = 252
EULER_GAMMA = 0.5772156649015329


def sharpe(r: np.ndarray, ann: int = ANN) -> float:
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(ann)) if sd > 0 else np.nan


def sortino(r: np.ndarray, ann: int = ANN) -> float:
    r = np.asarray(r, float)
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return float(r.mean() / downside * np.sqrt(ann)) if downside > 0 else np.nan


def max_drawdown(r: np.ndarray) -> float:
    """Worst peak-to-trough loss of compounded wealth, as a (negative) fraction."""
    logw = np.concatenate([[0.0], np.cumsum(np.log1p(np.asarray(r, float)))])
    return float(np.expm1((logw - np.maximum.accumulate(logw)).min()))


def psr(sr_daily: float, n: int, skew: float, kurt: float, sr_star_daily: float = 0.0) -> float:
    """P[true SR > sr_star] given a sample SR (non-annualised), skew and *raw*
    kurtosis of returns."""
    denom = np.sqrt(max(1.0 - skew * sr_daily + (kurt - 1.0) / 4.0 * sr_daily**2, 1e-12))
    return float(stats.norm.cdf((sr_daily - sr_star_daily) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_sr_daily: float) -> float:
    """E[max SR] of N independent zero-skill trials (non-annualised)."""
    if n_trials <= 1:
        return 0.0
    z = stats.norm.ppf
    return float(np.sqrt(var_sr_daily) * (
        (1 - EULER_GAMMA) * z(1 - 1.0 / n_trials) + EULER_GAMMA * z(1 - 1.0 / (n_trials * np.e))
    ))


def deflated_sharpe(r: np.ndarray, n_trials: int, var_sr_daily: float) -> float:
    r = np.asarray(r, float)
    sr = r.mean() / r.std(ddof=1)
    return psr(sr, len(r), stats.skew(r), stats.kurtosis(r, fisher=False),
               expected_max_sharpe(n_trials, var_sr_daily))


def stationary_bootstrap_idx(n: int, reps: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Index matrix (reps, n) for the Politis-Romano stationary bootstrap."""
    p = 1.0 / mean_block
    idx = np.empty((reps, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, reps)
    new_block = rng.random((reps, n)) < p
    fresh = rng.integers(0, n, (reps, n))
    for t in range(1, n):
        idx[:, t] = np.where(new_block[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def sharpe_ci(r: np.ndarray, reps: int, block: float, seed: int, alpha: float = 0.05) -> tuple[float, float]:
    r = np.asarray(r, float)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_idx(len(r), reps, block, rng)
    s = r[idx]
    srs = s.mean(1) / s.std(1, ddof=1) * np.sqrt(ANN)
    lo, hi = np.quantile(srs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def newey_west_var(d: np.ndarray, lags: int) -> float:
    d = np.asarray(d, float) - np.mean(d)
    n = len(d)
    v = d @ d / n
    for k in range(1, lags + 1):
        v += 2.0 * (1.0 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return float(v)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int) -> tuple[float, float]:
    """H0: equal expected loss. Returns (DM stat, one-sided p for 'b better than a').
    Harvey-Leybourne-Newbold small-sample correction, t(n-1) reference."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    h = lags + 1
    dm = d.mean() / np.sqrt(newey_west_var(d, lags) / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = float(dm * hln)
    return stat, float(1 - stats.t.cdf(stat, df=n - 1))


def summarise(r: pd.Series, w: pd.Series | None = None) -> dict:
    r = r.dropna()
    x = r.to_numpy()
    years = len(x) / ANN
    out = {
        "ann_return": float(x.mean() * ANN),
        "cagr": float(np.expm1(np.log1p(x).sum() / years)),
        "ann_vol": float(x.std(ddof=1) * np.sqrt(ANN)),
        "sharpe": sharpe(x),
        "sortino": sortino(x),
        "max_dd": max_drawdown(x),
        "skew": float(stats.skew(x)),
        "kurtosis": float(stats.kurtosis(x, fisher=False)),
        "hit_rate": float((x > 0).mean()),
        "years": years,
    }
    out["calmar"] = out["ann_return"] / abs(out["max_dd"]) if out["max_dd"] < 0 else np.nan
    if w is not None:
        out["turnover_ann"] = float(w.diff().abs().mean() * ANN)
        out["avg_gross"] = float(w.abs().mean())
        out["avg_net"] = float(w.mean())
    return out
