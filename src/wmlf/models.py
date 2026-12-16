"""Model zoo and purged-CV hyper-parameter selection.

Selection uses uniqueness-weighted log loss (a proper scoring rule) inside the
training window only. The outer walk-forward never sees a selection decision
based on its own test data.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .validation import PurgedKFold

GRIDS: dict[str, list[dict]] = {
    "logit": [{"C": c} for c in (0.01, 0.1, 1.0)],
    "lgbm": [
        {"num_leaves": nl, "min_child_samples": mcs}
        for nl, mcs in itertools.product((7, 15), (50, 200))
    ],
}


def make_model(name: str, params: dict, seed: int):
    if name == "logit":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=params["C"], max_iter=2000)),
        ])
    if name == "lgbm":
        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.02,
            num_leaves=params["num_leaves"],
            min_child_samples=params["min_child_samples"],
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=1.0,
            random_state=seed,
            deterministic=True,
            force_row_wise=True,
            n_jobs=2,
            verbose=-1,
        )
    raise KeyError(name)


def fit_model(model, X: np.ndarray, y: np.ndarray, w: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if isinstance(model, Pipeline):
            model.fit(X, y, clf__sample_weight=w)
        else:
            model.fit(X, y, sample_weight=w)
    return model


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.predict_proba(X)[:, 1]


def select_and_fit(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    w: pd.Series,
    t1: pd.Series,
    n_splits: int,
    embargo_pct: float,
    seed: int,
):
    """Pick hyper-parameters by purged k-fold weighted log loss, refit on all data."""
    cv = PurgedKFold(n_splits, embargo_pct)
    folds = list(cv.split(t1))
    Xv, yv, wv = X.to_numpy(), y.to_numpy(), w.to_numpy()
    scores = []
    for params in GRIDS[name]:
        losses = []
        for tr, te in folds:
            if len(np.unique(yv[tr])) < 2:
                continue
            m = fit_model(make_model(name, params, seed), Xv[tr], yv[tr], wv[tr])
            p = np.clip(predict_proba(m, Xv[te]), 1e-6, 1 - 1e-6)
            losses.append(log_loss(yv[te], p, sample_weight=wv[te], labels=[0, 1]))
        scores.append(float(np.mean(losses)))
    best = GRIDS[name][int(np.argmin(scores))]
    model = fit_model(make_model(name, best, seed), Xv, yv, wv)
    return model, best, scores
