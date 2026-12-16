"""Triple-barrier labels and sample-uniqueness weights (Lopez de Prado, 2018).

For every date t0 we open a hypothetical position and watch the log price path
over the next ``horizon`` days:

* upper barrier  log C_t0 + pt * sigma_t0 * sqrt(h)
* lower barrier  log C_t0 - sl * sigma_t0 * sqrt(h)
* vertical       t0 + h

The label is 1 if the path ends (first touch, or the vertical barrier) above the
entry price, else 0. ``t1`` is the date the outcome became known; it is what
purging uses to stop training labels from overlapping test labels.

Barrier width scales with the ex-ante volatility, so a label means "a move of
about one horizon-sigma" in quiet and in turbulent markets alike.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def triple_barrier(
    close: pd.Series,
    sigma: pd.Series,
    horizon: int,
    pt_mult: float = 1.0,
    sl_mult: float = 1.0,
) -> pd.DataFrame:
    logp = np.log(close.to_numpy(dtype=float))
    sig = sigma.to_numpy(dtype=float)
    n = len(logp)
    idx = close.index
    rows = []
    for i in range(n - horizon):  # events whose vertical barrier is inside the sample
        s = sig[i]
        if not np.isfinite(s) or s <= 0:
            continue
        width = s * np.sqrt(horizon)
        up, dn = pt_mult * width, -sl_mult * width
        path = logp[i + 1 : i + horizon + 1] - logp[i]
        hit_up = np.flatnonzero(path >= up)
        hit_dn = np.flatnonzero(path <= dn)
        first_up = hit_up[0] if len(hit_up) else horizon
        first_dn = hit_dn[0] if len(hit_dn) else horizon
        if first_up == horizon and first_dn == horizon:
            k, barrier = horizon - 1, "vertical"
        elif first_up < first_dn:
            k, barrier = first_up, "upper"
        else:  # ties (same day) resolved conservatively as the stop-loss
            k, barrier = first_dn, "lower"
        ret = path[k]
        rows.append((idx[i], idx[i + k + 1], ret, int(ret > 0), barrier, width))
    out = pd.DataFrame(rows, columns=["t0", "t1", "ret", "label", "barrier", "width"]).set_index("t0")
    return out


def average_uniqueness(t1: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Mean over each label's life [t0, t1] of 1 / (number of concurrent labels).

    Overlapping labels share information; weighting by uniqueness stops
    the model from treating 10 near-identical overlapping outcomes as 10
    independent observations.
    """
    pos = index.get_indexer
    start = pos(t1.index)
    end = pos(pd.DatetimeIndex(t1.to_numpy()))
    if (start < 0).any() or (end < 0).any():
        raise ValueError("event dates must be on the price index")
    conc = np.zeros(len(index) + 1)
    np.add.at(conc, start, 1)
    np.add.at(conc, end + 1, -1)
    conc = np.cumsum(conc)[:-1]
    inv = np.where(conc > 0, 1.0 / np.maximum(conc, 1), 0.0)
    csum = np.concatenate([[0.0], np.cumsum(inv)])
    u = (csum[end + 1] - csum[start]) / (end - start + 1)
    return pd.Series(u, index=t1.index, name="uniqueness")
