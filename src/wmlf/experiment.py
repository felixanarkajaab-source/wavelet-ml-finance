"""End-to-end experiment: data -> features -> labels -> walk-forward -> evaluation."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from . import backtest as bt
from . import metrics as mt
from .config import Config
from .data import load_asset, load_vix
from .features import build_feature_sets, ewm_vol
from .labeling import average_uniqueness, triple_barrier
from .models import predict_proba, select_and_fit
from .validation import walk_forward

log = logging.getLogger(__name__)


@dataclass
class AssetData:
    name: str
    prices: pd.DataFrame
    sigma: pd.Series
    labels: pd.DataFrame
    features: dict[str, pd.DataFrame]
    index: pd.DatetimeIndex  # dates where every feature set is defined


def prepare_asset(name: str, vix: pd.Series | None, cfg: Config) -> AssetData:
    px = load_asset(name)
    sigma = ewm_vol(np.log(px["close"]).diff(), cfg.vol_span)
    labels = triple_barrier(px["close"], sigma, cfg.horizon, cfg.pt_mult, cfg.sl_mult)
    feats = build_feature_sets(px, vix, cfg)
    # identical sample for every feature set, so comparisons are like-for-like
    common = None
    for f in feats.values():
        ok = f.replace([np.inf, -np.inf], np.nan).dropna().index
        common = ok if common is None else common.intersection(ok)
    feats = {k: v.loc[common] for k, v in feats.items()}
    log.info("%s: %d feature dates (%s .. %s), %d labels", name, len(common),
             common[0].date(), common[-1].date(), len(labels))
    return AssetData(name, px, sigma, labels, feats, common)


def run_walk_forward(a: AssetData, feature_set: str, model: str, cfg: Config):
    X = a.features[feature_set]
    lab = a.labels.loc[a.labels.index.intersection(a.index)]
    preds, fits = [], []
    for year, train_dates, pred_dates in walk_forward(lab["t1"], a.index, cfg.first_test_year, cfg.last_test_year):
        tr = lab.loc[train_dates]
        # uniqueness from the training events alone: test-period label timing
        # must not leak into training weights
        w = average_uniqueness(tr["t1"], a.prices.index)
        w = w / w.mean()
        est, params, cv_scores = select_and_fit(
            model, X.loc[tr.index], tr["label"], w, tr["t1"],
            cfg.inner_splits, cfg.embargo_pct, cfg.seed,
        )
        p = predict_proba(est, X.loc[pred_dates].to_numpy())
        preds.append(pd.Series(p, index=pred_dates))
        imp = None
        if model == "lgbm":
            imp = pd.Series(est.booster_.feature_importance("gain"), index=X.columns)
            imp = imp / imp.sum()
        fits.append({"year": year, "n_train": len(tr), "params": params,
                     "cv_logloss": cv_scores, "importance": imp})
    return pd.concat(preds).rename("prob"), fits


def classification_report(prob: pd.Series, lab: pd.DataFrame) -> tuple[dict, pd.Series, pd.Series]:
    """Scores on OOS dates that have a resolved label. Returns (summary,
    per-year AUC, per-sample log loss)."""
    j = lab.join(prob, how="inner")
    y, p = j["label"].to_numpy(), np.clip(j["prob"].to_numpy(), 1e-6, 1 - 1e-6)
    base = np.full_like(p, y.mean())
    per_sample = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    summary = {
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)),
        "logloss": float(log_loss(y, p)),
        "logloss_base_rate": float(log_loss(y, base)),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(((p > 0.5) == y).mean()),
    }
    by_year = j.groupby(j.index.year).apply(
        lambda g: roc_auc_score(g["label"], g["prob"]) if g["label"].nunique() == 2 else np.nan
    )
    return summary, by_year, pd.Series(per_sample, index=j.index)


def run(cfg: Config) -> dict:
    t_start = time.time()
    vix = load_vix() if cfg.use_vix else None
    results: dict = {"config": cfg.to_dict(), "assets": {}}
    strategy_returns: dict[tuple[str, str, str], pd.Series] = {}

    for asset in cfg.assets:
        a = prepare_asset(asset, vix, cfg)
        lab = a.labels.loc[a.labels.index.intersection(a.index)]
        res = {
            "audit": a.prices.attrs.get("audit", {}),
            "n_features": {k: v.shape[1] for k, v in a.features.items()},
            "sample": [str(a.index[0].date()), str(a.index[-1].date())],
            "label_barriers": lab["barrier"].value_counts().to_dict(),
            "label_base_rate": float(lab["label"].mean()),
            "combos": {},
        }
        losses = {}
        for fs in cfg.feature_sets:
            for model in cfg.model_names:
                t0 = time.time()
                prob, fits = run_walk_forward(a, fs, model, cfg)
                cls, auc_year, per_loss = classification_report(prob, lab)
                losses[(fs, model)] = per_loss
                w = bt.target_weights(prob, a.sigma, cfg.target_vol, cfg.max_leverage)
                pnl = bt.run(w, a.prices["close"], cfg.cost_bps, cfg.execution_lag)
                strategy_returns[(asset, fs, model)] = pnl["net"]
                imps = [f["importance"] for f in fits if f["importance"] is not None]
                res["combos"][f"{fs}|{model}"] = {
                    "classification": cls,
                    "auc_by_year": {int(k): float(v) for k, v in auc_year.items()},
                    "backtest": mt.summarise(pnl["net"], pnl["weight"]),
                    "gross_sharpe": mt.sharpe(pnl["gross"].to_numpy()),
                    "chosen_params": [{"year": f["year"], **f["params"]} for f in fits],
                    "importance": (pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False).to_dict()
                                   if imps else None),
                    "prob": prob,
                    "pnl": pnl,
                }
                log.info("%s %-16s %-5s AUC %.3f  SR %.2f  (%.0fs)", asset, fs, model, cls["auc"],
                         res["combos"][f"{fs}|{model}"]["backtest"]["sharpe"], time.time() - t0)

        # does the causal wavelet block improve forecasts? (DM test on log loss)
        res["dm_tests"] = {}
        for model in cfg.model_names:
            for other in ("classic+wavelet", "leaky_wavelet"):
                if ("classic", model) in losses and (other, model) in losses:
                    a_l, b_l = losses[("classic", model)].align(losses[(other, model)], join="inner")
                    stat, p = mt.diebold_mariano(a_l.to_numpy(), b_l.to_numpy(), lags=cfg.horizon)
                    res["dm_tests"][f"{other}|{model}"] = {
                        "dm_stat": stat, "p_value_one_sided": p,
                        "mean_logloss_gain": float((a_l - b_l).mean()),
                    }

        # benchmarks over exactly the OOS window, same lag and costs
        first = min(c["pnl"].index[0] for c in res["combos"].values())
        oos = a.prices.index[a.prices.index >= first]
        ones = pd.Series(1.0, index=a.index)
        bench = {
            "buy_and_hold": bt.run(ones, a.prices["close"], cfg.cost_bps, cfg.execution_lag),
            "vol_target_long": bt.run(bt.vol_scale(a.sigma.reindex(a.index), cfg.target_vol, cfg.max_leverage),
                                      a.prices["close"], cfg.cost_bps, cfg.execution_lag),
        }
        res["benchmarks"] = {}
        for k, pnl in bench.items():
            pnl = pnl.loc[pnl.index.isin(oos)]
            res["benchmarks"][k] = {"backtest": mt.summarise(pnl["net"], pnl["weight"]), "pnl": pnl}
        results["assets"][asset] = res

    # ---- selection-aware inference over every non-diagnostic strategy -------
    candidates = {k: v for k, v in strategy_returns.items() if k[1] not in cfg.diagnostic_sets}
    n_trials = len(candidates) + cfg.n_trials_extra
    srs = np.array([v.mean() / v.std(ddof=1) for v in candidates.values()])
    var_sr = float(srs.var(ddof=1)) if len(srs) > 1 else 0.0
    results["inference"] = {"n_trials": n_trials, "var_sr_daily": var_sr,
                            "expected_max_sr_ann": mt.expected_max_sharpe(n_trials, var_sr) * np.sqrt(252)}
    for (asset, fs, model), r in strategy_returns.items():
        x = r.to_numpy()
        c = results["assets"][asset]["combos"][f"{fs}|{model}"]["backtest"]
        c["psr"] = mt.psr(x.mean() / x.std(ddof=1), len(x), c["skew"], c["kurtosis"])
        c["dsr"] = mt.deflated_sharpe(x, n_trials, var_sr)
        c["sharpe_ci95"] = mt.sharpe_ci(x, cfg.bootstrap_reps, cfg.bootstrap_block, cfg.seed)
    for asset, res in results["assets"].items():
        for b in res["benchmarks"].values():
            x = b["pnl"]["net"].to_numpy()
            b["backtest"]["sharpe_ci95"] = mt.sharpe_ci(x, cfg.bootstrap_reps, cfg.bootstrap_block, cfg.seed)
    results["runtime_sec"] = time.time() - t_start
    return results
