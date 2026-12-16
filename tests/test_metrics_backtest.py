import numpy as np
import pandas as pd

from wmlf import backtest as bt
from wmlf import metrics as mt


def test_psr_half_at_zero_sharpe():
    assert np.isclose(mt.psr(0.0, 1000, 0.0, 3.0), 0.5)
    assert mt.psr(0.05, 2500, 0.0, 3.0) > 0.99


def test_expected_max_sharpe_grows_with_trials():
    vals = [mt.expected_max_sharpe(n, 1e-3) for n in (1, 2, 10, 100)]
    assert vals[0] == 0 and np.all(np.diff(vals) > 0)


def test_deflated_below_probabilistic():
    r = np.random.default_rng(0).normal(0.0004, 0.01, 2500)
    p = mt.psr(r.mean() / r.std(ddof=1), len(r), 0.0, 3.0)
    assert mt.deflated_sharpe(r, 20, 1e-3) < p


def test_max_drawdown_compounded():
    assert np.isclose(mt.max_drawdown(np.array([0.1, -0.5, 0.2])), -0.5)


def test_diebold_mariano_detects_better_forecast():
    rng = np.random.default_rng(1)
    a = rng.normal(1.0, 0.2, 2000)
    stat, p = mt.diebold_mariano(a, a - 0.05, lags=10)
    assert stat > 3 and p < 0.01
    rev, p_rev = mt.diebold_mariano(a - 0.05, a, lags=10)
    assert np.isclose(rev, -stat) and p_rev > 0.99


def test_bootstrap_ci_brackets_point_estimate():
    r = np.random.default_rng(2).normal(0.0005, 0.01, 1500)
    lo, hi = mt.sharpe_ci(r, 300, 20, seed=0)
    assert lo < mt.sharpe(r) < hi


def test_backtest_timing_and_costs():
    idx = pd.bdate_range("2020-01-01", periods=6)
    close = pd.Series([100, 101, 102, 103, 104, 105.0], index=idx)
    w = pd.Series([1.0, 1.0, -1.0, -1.0, -1.0, -1.0], index=idx)
    out = bt.run(w, close, cost_bps=10, execution_lag=1)
    r = close.pct_change()
    # weight decided at close idx[0] is held over idx[1]->idx[2] (lag 1)
    assert out.index[0] == idx[2]
    assert np.isclose(out.loc[idx[2], "gross"], r[idx[2]])
    assert np.isclose(out.loc[idx[2], "cost"], 1.0 * 10e-4)  # initial entry
    assert np.isclose(out.loc[idx[4], "weight"], -1.0)
    assert np.isclose(out.loc[idx[4], "cost"], 2.0 * 10e-4)  # flip long -> short
