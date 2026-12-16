"""Signal-to-P&L with explicit timing and costs.

Timing (``execution_lag = 1``, the default):
    close t      features + prediction p_t
    close t+1    trade to target weight w_t        (one full day of slack)
    t+1 -> t+2   position earns the close-to-close return
The dataset's opening prices before ~2008 are mostly just the previous close
(see the data audit), so we never assume an open fill.

Sizing: w_t = (2 p_t - 1) * target_vol / (sigma_t * sqrt(252)), capped at
``max_leverage``. The conviction term is the model's edge; the volatility term
targets constant ex-ante risk. Costs are ``cost_bps`` per unit of turnover.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def vol_scale(sigma: pd.Series, target_vol: float, max_leverage: float) -> pd.Series:
    return (target_vol / (sigma * np.sqrt(ANN))).clip(upper=max_leverage)


def target_weights(prob: pd.Series, sigma: pd.Series, target_vol: float, max_leverage: float) -> pd.Series:
    w = (2.0 * prob - 1.0) * vol_scale(sigma.reindex(prob.index), target_vol, max_leverage)
    return w.clip(-max_leverage, max_leverage)


def run(
    weights: pd.Series,
    close: pd.Series,
    cost_bps: float,
    execution_lag: int,
) -> pd.DataFrame:
    """Daily net simple returns of holding ``weights`` (decided at each close)."""
    r = close.pct_change()
    # days without a fresh signal keep the previous position
    w = weights.reindex(close.index)
    w = w.loc[weights.index[0]:].ffill().reindex(close.index)
    held = w.shift(1 + execution_lag)
    trade = held.diff().abs()
    first = held.first_valid_index()
    trade.loc[first] = abs(held.loc[first])  # initial entry is a trade too
    gross = held * r
    cost = trade * cost_bps * 1e-4
    out = pd.DataFrame({"weight": held, "gross": gross, "cost": cost, "net": gross - cost})
    return out.loc[held.first_valid_index():].dropna(subset=["weight"])
