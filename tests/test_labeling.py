import numpy as np
import pandas as pd

from wmlf.labeling import average_uniqueness, triple_barrier


def _series(path):
    idx = pd.bdate_range("2020-01-01", periods=len(path))
    return pd.Series(np.exp(np.asarray(path, float)), index=idx), idx


def test_upper_lower_vertical_and_tie():
    # sigma 0.01, h 4 -> barrier width 0.02
    close, idx = _series([0, 0.005, 0.025, 0.0, 0.0, -0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    sigma = pd.Series(0.01, index=idx)
    lab = triple_barrier(close, sigma, horizon=4)
    assert lab.loc[idx[0], "barrier"] == "upper" and lab.loc[idx[0], "t1"] == idx[2]
    assert lab.loc[idx[0], "label"] == 1
    assert lab.loc[idx[3], "barrier"] == "lower" and lab.loc[idx[3], "t1"] == idx[5]
    assert lab.loc[idx[3], "label"] == 0
    assert lab.loc[idx[6], "barrier"] == "vertical" and lab.loc[idx[6], "t1"] == idx[10]
    assert len(lab) == len(idx) - 4  # last h dates have no complete outcome


def test_label_end_is_strictly_after_start():
    rng = np.random.default_rng(0)
    close, idx = _series(rng.normal(0, 0.01, 500).cumsum())
    lab = triple_barrier(close, pd.Series(0.01, index=idx), horizon=10)
    assert (lab["t1"] > lab.index).all()
    assert ((lab["t1"] - lab.index).dt.days <= 14 + 4).all()


def test_uniqueness():
    idx = pd.bdate_range("2020-01-01", periods=10)
    # two disjoint labels -> uniqueness 1
    t1 = pd.Series([idx[1], idx[4]], index=[idx[0], idx[3]])
    np.testing.assert_allclose(average_uniqueness(t1, idx), [1.0, 1.0])
    # two identical labels -> 0.5 each
    t1 = pd.Series([idx[2], idx[2]], index=pd.DatetimeIndex([idx[0], idx[0]]))
    np.testing.assert_allclose(average_uniqueness(t1, idx), [0.5, 0.5])
    # partial overlap: [0,2] and [2,4] share one day
    t1 = pd.Series([idx[2], idx[4]], index=[idx[0], idx[2]])
    np.testing.assert_allclose(average_uniqueness(t1, idx), [(1 + 1 + 0.5) / 3] * 2)
