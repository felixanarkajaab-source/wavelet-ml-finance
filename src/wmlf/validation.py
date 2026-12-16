"""Leakage-safe validation for overlapping financial labels.

* :class:`PurgedKFold` - k contiguous folds; training observations whose label
  interval [t0, t1] overlaps the test interval are purged, and observations that
  start within an embargo after the test fold are dropped (serial correlation
  in features leaks information backwards otherwise).
* :func:`walk_forward` - the outer loop that produces every reported number:
  retrain on Jan 1 of each test year, using only labels already *resolved*
  (t1 < first test date), then predict the whole year.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


class PurgedKFold:
    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.01):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(self, t1: pd.Series) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """``t1``: label end time, indexed by label start time t0 (sorted)."""
        if not t1.index.is_monotonic_increasing:
            raise ValueError("t1 must be sorted by t0")
        t0 = t1.index.to_numpy()
        t1v = t1.to_numpy()
        n = len(t1)
        embargo = int(np.ceil(n * self.embargo_pct))
        for test in np.array_split(np.arange(n), self.n_splits):
            lo, hi = test[0], test[-1]
            test_start, test_end = t0[lo], t1v[test].max()
            overlap = (t0 <= test_end) & (t1v >= test_start)
            emb_end = min(hi + embargo, n - 1)
            embargoed = np.zeros(n, bool)
            embargoed[hi + 1 : emb_end + 1] = True
            train = np.flatnonzero(~overlap & ~embargoed)
            yield train, test


def walk_forward(
    t1: pd.Series,
    feature_index: pd.DatetimeIndex,
    first_year: int,
    last_year: int,
) -> Iterator[tuple[int, pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Yield (year, train label dates, prediction dates).

    Training labels must be fully resolved before the first prediction date, so
    nothing that happened in the test year can leak into the fit.
    """
    for year in range(first_year, last_year + 1):
        pred = feature_index[feature_index.year == year]
        if not len(pred):
            continue
        cutoff = pred[0]
        train = t1.index[(t1.to_numpy() < cutoff)]
        yield year, train, pred
