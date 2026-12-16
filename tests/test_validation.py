import numpy as np
import pandas as pd
import pytest

from wmlf.validation import PurgedKFold, walk_forward


@pytest.fixture
def t1():
    idx = pd.bdate_range("2010-01-01", periods=600)
    ends = idx[np.minimum(np.arange(600) + 10, 599)]
    return pd.Series(ends, index=idx)


def test_purged_kfold_has_no_label_overlap(t1):
    for train, test in PurgedKFold(5, 0.01).split(t1):
        test_start, test_end = t1.index[test[0]], t1.iloc[test].max()
        tr0, tr1 = t1.index[train], t1.iloc[train].to_numpy()
        assert not np.any((tr0 <= test_end) & (tr1 >= test_start))
        assert len(np.intersect1d(train, test)) == 0


def test_purged_kfold_embargo(t1):
    emb = int(np.ceil(600 * 0.05))
    for train, test in PurgedKFold(5, 0.05).split(t1):
        after = np.arange(test[-1] + 1, min(test[-1] + emb, 599) + 1)
        assert len(np.intersect1d(train, after)) == 0


def test_folds_cover_sample_once(t1):
    tests = np.concatenate([te for _, te in PurgedKFold(4).split(t1)])
    assert np.array_equal(np.sort(tests), np.arange(600))


def test_walk_forward_uses_only_resolved_labels(t1):
    for year, train, pred in walk_forward(t1, t1.index, 2011, 2012):
        assert (pred.year == year).all()
        assert (t1.loc[train] < pred[0]).all()
        assert train.max() < pred[0]
