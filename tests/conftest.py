import numpy as np
import pandas as pd
import pytest

from wmlf.config import Config


@pytest.fixture(scope="session")
def ohlcv() -> pd.DataFrame:
    """1,200 business days of a GARCH-like random walk with consistent OHLCV."""
    rng = np.random.default_rng(42)
    n = 1200
    vol = np.empty(n)
    r = np.empty(n)
    v = 0.01
    for t in range(n):
        v = np.sqrt(1e-6 + 0.08 * (r[t - 1] if t else 0) ** 2 + 0.9 * v**2)
        vol[t] = v
        r[t] = v * rng.standard_t(5) / np.sqrt(5 / 3)
    close = 100 * np.exp(np.cumsum(r))
    open_ = close * np.exp(rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.004, n)))
    idx = pd.bdate_range("2001-01-01", periods=n, name="date")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.lognormal(20, 0.3, n)}, index=idx)


@pytest.fixture(scope="session")
def vix(ohlcv) -> pd.Series:
    rng = np.random.default_rng(1)
    return pd.Series(np.exp(3 + 0.3 * np.sin(np.arange(len(ohlcv)) / 50) + rng.normal(0, 0.05, len(ohlcv))),
                     index=ohlcv.index, name="vix")


@pytest.fixture(scope="session")
def cfg() -> Config:
    return Config()
