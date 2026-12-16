"""Data loading and auditing.

Prices: daily S&P 500 and Nasdaq Composite, 1999-2018, shipped with the ``arch``
package (originally from Yahoo Finance), so the study is reproducible offline.
VIX: CBOE daily close from the public ``datasets/finance-vix`` repository,
cached under ``data/`` after the first download.

Any OHLCV CSV (``date,open,high,low,close,volume``) can be used instead through
:func:`load_csv`.
"""
from __future__ import annotations

import importlib
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

ARCH_DATASETS = {"sp500": "arch.data.sp500", "nasdaq": "arch.data.nasdaq"}
VIX_URL = "https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


class DataError(ValueError):
    """Raised when a series fails a hard audit check."""


def _standardise(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns=lambda c: str(c).strip().lower())
    if "adj close" in df.columns:
        df["close"] = df["adj close"]
    missing = {"open", "high", "low", "close", "volume"} - set(df.columns)
    if missing:
        raise DataError(f"missing columns: {sorted(missing)}")
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    return df


def audit(df: pd.DataFrame, name: str = "series") -> pd.DataFrame:
    """Hard checks raise; soft findings are logged and stored in ``df.attrs``."""
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
    if df.index.has_duplicates:
        raise DataError(f"{name}: duplicated dates")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise DataError(f"{name}: non-positive prices")
    if df["close"].isna().any():
        raise DataError(f"{name}: missing closes")

    findings = {}
    bad_hl = (df["high"] < df[["open", "close"]].max(axis=1) - 1e-9) | (
        df["low"] > df[["open", "close"]].min(axis=1) + 1e-9
    )
    findings["ohlc_inconsistent_days"] = int(bad_hl.sum())
    gap = (df["open"] / df["close"].shift() - 1).abs()
    stale_open = (gap < 1e-9).groupby(df.index.year).mean()
    findings["years_open_equals_prev_close_gt50pct"] = [
        int(y) for y, v in stale_open.items() if v > 0.5
    ]
    r = np.log(df["close"]).diff()
    findings["abs_logret_gt_15pct_days"] = int((r.abs() > 0.15).sum())
    findings["calendar_gaps_gt_5d"] = int((df.index.to_series().diff().dt.days > 5).sum())
    findings["zero_volume_days"] = int((df["volume"] == 0).sum())
    for k, v in findings.items():
        if v:
            log.info("%s audit: %s = %s", name, k, v)
    df.attrs["audit"] = findings
    return df


def load_asset(name: str) -> pd.DataFrame:
    if name not in ARCH_DATASETS:
        raise KeyError(f"unknown asset {name!r}; use load_csv for custom data")
    raw = importlib.import_module(ARCH_DATASETS[name]).load()
    return audit(_standardise(raw), name)


def load_csv(path: str | Path, date_col: str = "date") -> pd.DataFrame:
    raw = pd.read_csv(path, parse_dates=[date_col]).set_index(date_col)
    return audit(_standardise(raw), Path(path).stem)


def load_vix(cache_dir: Path = DATA_DIR) -> pd.Series | None:
    """CBOE VIX close. Returns ``None`` (and the VIX features are dropped) if the
    file is neither cached nor downloadable."""
    cache = cache_dir / "vix_daily.csv"
    if not cache.exists():
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(VIX_URL, cache)
        except Exception as exc:  # pragma: no cover - network dependent
            log.warning("VIX unavailable (%s); continuing without VIX features", exc)
            return None
    vix = pd.read_csv(cache, parse_dates=["DATE"]).set_index("DATE")["CLOSE"].astype(float)
    vix.index = pd.DatetimeIndex(vix.index).normalize()
    vix.index.name = "date"
    vix = vix[~vix.index.duplicated()].sort_index()
    if (vix <= 0).any():
        raise DataError("VIX: non-positive values")
    return vix.rename("vix")
