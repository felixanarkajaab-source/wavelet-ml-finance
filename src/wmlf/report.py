"""Figures, tables and machine-readable outputs for a finished run."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from . import wavelets as wv  # noqa: E402
from .config import Config  # noqa: E402
from .data import load_asset  # noqa: E402
from .features import ewm_vol, wavelet_features  # noqa: E402

# palette: fixed categorical order, sequential blue, diverging blue-gray-red
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list(
    "div", ["#1757ac", "#519ced", "#efefef", "#eb6263", "#b3292a"])

LABELS = {
    "classic|logit": "Classic · logistic",
    "classic|lgbm": "Classic · LightGBM",
    "classic+wavelet|logit": "Classic + wavelet · logistic",
    "classic+wavelet|lgbm": "Classic + wavelet · LightGBM",
    "leaky_wavelet|logit": "Leaky wavelet · logistic (diagnostic)",
    "leaky_wavelet|lgbm": "Leaky wavelet · LightGBM (diagnostic)",
    "buy_and_hold": "Buy & hold",
    "vol_target_long": "Vol-targeted long",
}
ASSET_NAMES = {"sp500": "S&P 500", "nasdaq": "Nasdaq Composite"}


def _style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b3b3b3")
    ax.tick_params(colors=INK2, labelsize=9)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _title(fig, title, subtitle=None):
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / h, title, ha="left", va="top", fontsize=13, color=INK, weight="bold")
    if subtitle:
        fig.text(0.01, 1 - 0.42 / h, subtitle, ha="left", va="top", fontsize=9.5, color=INK2, linespacing=1.4)


def _save(fig, path):
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_cwt(cfg: Config, out: Path):
    px = load_asset("sp500")
    r = np.log(px["close"]).diff().dropna()
    periods = 2 ** np.linspace(1, 8, 64)
    power, coi = wv.cwt_scalogram(r.to_numpy(), periods)
    # display only: 21-day moving average along time, as in Torrence & Compo
    power = pd.DataFrame(power.T).rolling(21, center=True, min_periods=1).mean().to_numpy().T
    fig, ax = plt.subplots(figsize=(11, 4.8))
    fig.subplots_adjust(left=0.07, right=0.93, top=0.8, bottom=0.11)
    x = r.index.to_numpy()
    lp = np.log10(power + 1e-6)
    vmin, vmax = np.percentile(lp, [5, 99.5])
    m = ax.pcolormesh(x, np.log2(periods), lp, cmap=SEQ, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    coi_l = np.log2(np.clip(coi, periods[0], periods[-1]))
    ax.fill_between(x, coi_l, np.log2(periods[-1]), color="white", alpha=0.65, lw=0)
    ax.plot(x, coi_l, color=INK2, lw=1, ls="--")
    ax.text(x[len(x) // 2], 7.6, "shaded: cone of influence (edge-affected)", color=INK, fontsize=8.5,
            ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_yticks(np.arange(1, 9))
    ax.set_yticklabels([f"{2**k}" for k in range(1, 9)])
    ax.set_ylabel("Period (trading days)", color=INK2, fontsize=9.5)
    _style(ax, grid_axis="none")
    ax.grid(False)
    cb = fig.colorbar(m, ax=ax, pad=0.01, fraction=0.025)
    cb.set_label("log10 power (var.-normalised)", color=INK2, fontsize=8.5)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    _title(fig, "CWT scalogram of S&P 500 daily log returns, 1999–2018",
           "Complex Morlet (cmor1.5-1.0), 21-day time smoothing for display. Power clusters in 2000–02, 2008–09, "
           "2011 and 2015–16.\nAnalysis only: the CWT is two-sided, so nothing from this figure is used as a feature.")
    _save(fig, out / "fig1_cwt_scalogram.png")


def fig_causal_vs_leaky(cfg: Config, out: Path):
    px = load_asset("sp500")
    causal = wavelet_features(px, cfg, causal=True)
    leaky = wavelet_features(px, cfg, causal=False)
    logp = np.log(px["close"])
    sigma = ewm_vol(logp.diff(), cfg.vol_span)
    den_c = np.exp(logp - causal["wv_trend_dev"] * sigma)
    den_l = np.exp(logp - leaky["wv_trend_dev"] * sigma)
    sl = slice("2008-12-15", "2009-05-29")
    p = px["close"].loc[sl]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.13, right=0.8, top=0.86, bottom=0.07, hspace=0.3)
    ax.plot(p.index, p, color="#9c9c9c", lw=1.2, marker="o", ms=2.5)
    ax.plot(p.index, den_c.loc[sl], color=C1, lw=2)
    ax.plot(p.index, den_l.loc[sl], color=C2, lw=2)
    bottom = p.idxmin()
    ax.axvline(bottom, color=INK2, lw=0.8, ls=":")
    ax.text(bottom, p.max() * 1.0, " market low, 9 Mar 2009", color=INK2, fontsize=8.5, va="top")
    end = p.index[-1]
    lab = [(p.iloc[-1], "S&P 500 close", "#9c9c9c"),
           (den_c.loc[sl].iloc[-1], "Causal (real-time) denoise", C1),
           (den_l.loc[sl].iloc[-1], "Full-sample denoise (leaky)", C2)]
    lab.sort(key=lambda t: t[0])
    ys = [t[0] for t in lab]
    for i in range(1, 3):
        ys[i] = max(ys[i], ys[i - 1] + 22)
    for (v, txt, c), y in zip(lab, ys):
        ax.text(end + pd.Timedelta(days=5), y, txt, color=INK, fontsize=9, va="center")
        ax.plot([end + pd.Timedelta(days=2)], [y], marker="s", color=c, ms=6, clip_on=False)
    ax.set_ylabel("Index level", color=INK2, fontsize=9.5)
    _style(ax)
    _style(ax)
    ax.tick_params(axis="x", labelbottom=True)
    # panel B: information about the future carried by each feature
    fwd = logp.shift(-cfg.horizon) - logp
    feats = ["wv_trend_dev", "wv_trend_slope_5", "wv_mra_d1", "wv_mra_d3", "wv_mra_d5"]
    rho_c = [causal[f].corr(fwd, method="spearman") for f in feats]
    rho_l = [leaky[f].corr(fwd, method="spearman") for f in feats]
    yy = np.arange(len(feats))
    ax2.barh(yy + 0.2, rho_c, 0.38, color=C1, label="Causal", edgecolor="white")
    ax2.barh(yy - 0.2, rho_l, 0.38, color=C2, label="Leaky", edgecolor="white")
    for y, v in zip(yy + 0.2, rho_c):
        ax2.text(v + (0.01 if v >= 0 else -0.01), y, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                 fontsize=8, color=INK)
    for y, v in zip(yy - 0.2, rho_l):
        ax2.text(v + (0.01 if v >= 0 else -0.01), y, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                 fontsize=8, color=INK)
    ax2.set_yticks(yy)
    ax2.set_yticklabels(feats, fontsize=9, color=INK)
    ax2.axvline(0, color=INK, lw=0.8)
    ax2.set_xlim(-0.55, 0.35)
    ax2.set_xlabel(f"Spearman correlation with the next {cfg.horizon}-day log return, S&P 500 1999–2018",
                   color=INK2, fontsize=9)
    ax2.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax2, grid_axis="x")
    _title(fig, "Why causality matters: the same DWT denoiser, run two ways, around the March 2009 low",
           f"{cfg.wavelet}, level {cfg.denoise_levels}, {cfg.threshold} soft threshold. Causal = trailing "
           f"{cfg.window}-day window, right-edge value only. Leaky = one transform of the whole 1999–2018 series.\n"
           "Top: the two trend estimates look alike by eye. Bottom: the leaky versions carry strong information about "
           "returns that have not happened yet; the causal ones do not.")
    _save(fig, out / "fig2_causal_vs_leaky_denoise.png")


def fig_spectrum(cfg: Config, out: Path):
    px = load_asset("sp500")
    f = wavelet_features(px, cfg, causal=True)
    cols = [f"wv_spec_d{j}" for j in range(1, cfg.spectrum_levels + 1)]
    m = f[cols].dropna().resample("ME").mean()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    fig.subplots_adjust(left=0.1, right=0.93, top=0.76, bottom=0.12)
    lim = np.nanpercentile(np.abs(m.to_numpy()), 98)
    edges = m.index.append(pd.DatetimeIndex([m.index[-1] + pd.offsets.MonthEnd(1)]))
    mesh = ax.pcolormesh(edges, np.arange(len(cols) + 1), m.T.to_numpy(), cmap=DIV,
                         norm=TwoSlopeNorm(0, -lim, lim), shading="flat")
    ax.set_yticks(np.arange(len(cols)) + 0.5)
    ax.set_yticklabels([f"{2**j}–{2**(j+1)} d" for j in range(1, cfg.spectrum_levels + 1)])
    _style(ax, grid_axis="none")
    ax.grid(False)
    cb = fig.colorbar(mesh, ax=ax, pad=0.01, fraction=0.025)
    cb.set_label("log(share / white-noise share)", color=INK2, fontsize=8.5)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    _title(fig, "Causal MODWT variance spectrum of S&P 500 returns (feature wv_spec_d1..d5)",
           "Red: more variance at that scale than white noise (persistence). Blue: less (mean reversion). "
           "Trailing 256-day window, monthly average.")
    _save(fig, out / "fig3_modwt_spectrum.png")


def fig_equity(results: dict, out: Path):
    assets = list(results["assets"])
    fig, axes = plt.subplots(1, len(assets), figsize=(13, 5), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.84, top=0.8, bottom=0.08, wspace=0.55)
    series = [("classic+wavelet|lgbm", C1), ("classic|lgbm", C2), ("vol_target_long", C3), ("buy_and_hold", C4)]
    for ax, asset in zip(axes[0], assets):
        res = results["assets"][asset]
        ends = []
        for key, color in series:
            pnl = res["combos"][key]["pnl"] if key in res["combos"] else res["benchmarks"][key]["pnl"]
            r = pnl["net"]
            r = r * (0.10 / (r.std() * np.sqrt(252)))  # display only: equal 10% realised vol
            wealth = np.exp(np.log1p(r).cumsum())
            ax.plot(wealth.index, wealth, color=color, lw=2)
            ends.append([wealth.iloc[-1], LABELS[key], color, wealth.index[-1]])
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 0.75, 1, 1.5, 2, 3, 4]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(ASSET_NAMES.get(asset, asset), loc="left", fontsize=11, color=INK)
        ax.axhline(1, color=INK2, lw=0.8)
        _style(ax)
        # direct labels, nudged apart in log space
        ends.sort(key=lambda e: e[0])
        ys = np.log([e[0] for e in ends])
        lo, hi = ax.get_ylim()
        gap = 0.075 * (np.log(hi) - np.log(lo))
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + gap)
        for (v, lab, c, x), y in zip(ends, ys):
            ax.text(x + pd.Timedelta(days=130), np.exp(y), f"{lab}  {v:.2f}", color=INK, fontsize=8.5, va="center")
            ax.plot([x + pd.Timedelta(days=50)], [np.exp(y)], marker="s", color=c, ms=6, clip_on=False)
    axes[0][0].set_ylabel("Growth of 1, log scale", color=INK2, fontsize=9.5)
    cfg = results["config"]
    _title(fig, "Out-of-sample walk-forward equity, net of costs, every series scaled to 10% realised volatility",
           f"Retrained every January; {cfg['cost_bps']:.0f} bp per unit turnover; {cfg['execution_lag']}-day "
           "execution lag. Scaling is for display only (it uses hindsight); Sharpe ratios in the tables are unaffected.")
    _save(fig, out / "fig4_equity_curves.png")


def fig_leakage(results: dict, out: Path):
    assets = list(results["assets"])
    groups = [(a, m) for a in assets for m in ("logit", "lgbm")]
    sets = [("classic", C2, "Classic"), ("classic+wavelet", C1, "Classic + causal wavelet"),
            ("leaky_wavelet", C3, "Classic + leaky wavelet")]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.14)
    width = 0.26
    for k, (fs, color, lab) in enumerate(sets):
        vals = [results["assets"][a]["combos"][f"{fs}|{m}"]["classification"]["auc"] for a, m in groups]
        xs = np.arange(len(groups)) + (k - 1) * (width + 0.015)
        ax.bar(xs, np.array(vals) - 0.5, width, bottom=0.5, color=color, label=lab, edgecolor="white", lw=1)
        for x, v in zip(xs, vals):
            ax.text(x, max(v, 0.5) + 0.006, f"{v:.3f}", ha="center", fontsize=8, color=INK)
    ax.axhline(0.5, color=INK, lw=1)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"{ASSET_NAMES[a]}\n{'Logistic' if m == 'logit' else 'LightGBM'}" for a, m in groups],
                       fontsize=9, color=INK2)
    ax.set_ylabel("Out-of-sample ROC AUC", color=INK2, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.08))
    _style(ax)
    _title(fig, "The look-ahead trap: same features, same models, only the transform's causality differs",
           "AUC 0.5 = no skill. Leaky = DWT denoising and MRA run once on the full sample, a common mistake in "
           "wavelet-forecasting studies.")
    _save(fig, out / "fig5_leakage_auc.png")


def fig_auc_by_year(results: dict, out: Path):
    assets = list(results["assets"])
    fig, axes = plt.subplots(1, len(assets), figsize=(12, 4.2), squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.12, wspace=0.08)
    keys = [("classic|lgbm", C2), ("classic+wavelet|lgbm", C1)]
    for ax, asset in zip(axes[0], assets):
        for key, color in keys:
            d = pd.Series(results["assets"][asset]["combos"][key]["auc_by_year"])
            ax.plot(d.index, d.values, color=color, lw=2, marker="o", ms=5, label=LABELS[key])
        ax.axhline(0.5, color=INK, lw=1)
        ax.set_title(ASSET_NAMES.get(asset, asset), loc="left", fontsize=11, color=INK)
        _style(ax)
    axes[0][0].set_ylabel("ROC AUC (per test year)", color=INK2, fontsize=9.5)
    axes[0][0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 1.02))
    _title(fig, "Out-of-sample AUC by test year, LightGBM",
           "Each point is a year the model never saw. Variation across years is the honest error bar.")
    _save(fig, out / "fig6_auc_by_year.png")


def fig_importance(results: dict, out: Path, top: int = 15):
    imps = [pd.Series(r["combos"]["classic+wavelet|lgbm"]["importance"]) for r in results["assets"].values()]
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    fig.subplots_adjust(left=0.22, right=0.96, top=0.82, bottom=0.11)
    colors = [C1 if k.startswith("wv_") else C2 for k in imp.index]
    ax.barh(imp.index, imp.values, color=colors, edgecolor="white", height=0.72)
    for y, v in enumerate(imp.values):
        ax.text(v + 0.001, y, f"{v:.1%}", va="center", fontsize=8, color=INK)
    ax.tick_params(axis="y", labelsize=9, colors=INK)
    _style(ax, grid_axis="x")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C1, label="Wavelet"), Patch(color=C2, label="Classic")],
              frameon=False, fontsize=9, loc="lower right")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Share of total split gain (mean over yearly refits and both assets)", color=INK2, fontsize=9)
    _title(fig, "What LightGBM used: top 15 features, classic + wavelet set",
           "In-sample split gain, not out-of-sample value. The MODWT spectrum features take a large share of the\n"
           "gain, yet adding them worsens out-of-sample log loss: the model fits scale structure that does not persist.")
    _save(fig, out / "fig7_feature_importance.png")


# ---------------------------------------------------------------------------
def _md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row.to_numpy()]) + " |")
    return "\n".join(lines)


def tables(results: dict) -> dict[str, pd.DataFrame]:
    cls_rows, bt_rows, dm_rows = [], [], []
    for asset, res in results["assets"].items():
        for key, c in res["combos"].items():
            k = c["classification"]
            cls_rows.append({
                "Asset": ASSET_NAMES[asset], "Model": LABELS[key], "n": k["n"],
                "AUC": f"{k['auc']:.3f}", "Log loss": f"{k['logloss']:.4f}",
                "Base-rate log loss": f"{k['logloss_base_rate']:.4f}", "Brier": f"{k['brier']:.4f}",
                "Accuracy": f"{k['accuracy']:.1%}", "Base rate": f"{k['base_rate']:.1%}",
            })
        for key, b in list(res["combos"].items()) + list(res["benchmarks"].items()):
            s = b["backtest"]
            lo, hi = s["sharpe_ci95"]
            bt_rows.append({
                "Asset": ASSET_NAMES[asset], "Strategy": LABELS[key],
                "Sharpe": f"{s['sharpe']:.2f}", "95% CI (block bootstrap)": f"[{lo:.2f}, {hi:.2f}]",
                "Gross Sharpe": f"{b.get('gross_sharpe', np.nan):.2f}" if "gross_sharpe" in b else "–",
                "CAGR": f"{s['cagr']:.1%}", "Vol": f"{s['ann_vol']:.1%}", "Max DD": f"{s['max_dd']:.1%}",
                "Turnover/yr": f"{s['turnover_ann']:.1f}", "Net exposure": f"{s['avg_net']:.2f}",
                "PSR": f"{s['psr']:.2f}" if "psr" in s else "–",
                "DSR": f"{s['dsr']:.2f}" if "dsr" in s else "–",
            })
        for key, d in res["dm_tests"].items():
            fs, model = key.split("|")
            dm_rows.append({
                "Asset": ASSET_NAMES[asset], "Comparison": f"{LABELS[key]} vs {LABELS['classic|' + model]}",
                "Mean log-loss gain": f"{d['mean_logloss_gain']:+.4f}", "DM stat (HLN)": f"{d['dm_stat']:+.2f}",
                "p (one-sided)": f"{d['p_value_one_sided']:.3f}",
            })
    out = {}
    for name, rows in (("classification", cls_rows), ("backtest", bt_rows), ("dm", dm_rows)):
        df = pd.DataFrame(rows).set_index("Asset")
        out[name] = df
    return out


def feature_stability(cfg: Config) -> pd.DataFrame:
    """Univariate AUC of each causal feature for the 10-day label, before vs
    during the out-of-sample period. 0.5 = no information; a crossing of 0.5
    means the sign of the relationship flipped."""
    from sklearn.metrics import roc_auc_score

    from .data import load_vix
    from .experiment import prepare_asset

    vix = load_vix() if cfg.use_vix else None
    rows = {}
    for asset in cfg.assets:
        a = prepare_asset(asset, vix, cfg)
        lab = a.labels.loc[a.labels.index.intersection(a.index)]
        X = a.features["classic+wavelet"]
        pre = lab.index[lab.index.year < cfg.first_test_year]
        post = lab.index[lab.index.year >= cfg.first_test_year]
        for c in X.columns:
            rows.setdefault(c, {})[f"{ASSET_NAMES[asset]} pre-{cfg.first_test_year}"] = roc_auc_score(
                lab.loc[pre, "label"], X.loc[pre, c])
            rows[c][f"{ASSET_NAMES[asset]} {cfg.first_test_year}+"] = roc_auc_score(
                lab.loc[post, "label"], X.loc[post, c])
    df = pd.DataFrame(rows).T
    df.index.name = "Feature"
    return df


def write(results: dict, out_dir: Path, cfg: Config) -> None:
    out_dir = Path(out_dir)
    figs = out_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    # machine-readable
    preds = []
    for asset, res in results["assets"].items():
        for key, c in res["combos"].items():
            preds.append(c["prob"].rename("prob").to_frame().assign(asset=asset, combo=key))
    pd.concat(preds).to_csv(out_dir / "oos_predictions.csv", float_format="%.6f")

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items() if k not in ("prob", "pnl")}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o

    (out_dir / "results.json").write_text(json.dumps(clean(results), indent=2, default=str))

    for f in (fig_cwt, fig_causal_vs_leaky, fig_spectrum):
        f(cfg, figs)
    for f in (fig_equity, fig_leakage, fig_auc_by_year, fig_importance):
        f(results, figs)

    t = tables(results)
    inf = results["inference"]
    md = [
        "# Results (generated by `wmlf run`; do not edit by hand)",
        "",
        f"Out-of-sample period: {cfg.first_test_year}–{cfg.last_test_year}, walk-forward, retrained yearly. "
        f"Runtime {results['runtime_sec']:.0f}s.",
        "",
        "## 1. Forecast quality (labelled out-of-sample dates)",
        "",
        _md_table(t["classification"]),
        "",
        "## 2. Do causal wavelet features improve forecasts? Diebold–Mariano on per-sample log loss",
        "",
        f"Newey–West lag = {cfg.horizon} (label horizon), Harvey–Leybourne–Newbold correction. "
        "Positive gain = lower log loss than the classic-only model.",
        "",
        _md_table(t["dm"]),
        "",
        "## 3. Trading performance, net of costs",
        "",
        f"DSR deflates each Sharpe for selection across N = {inf['n_trials']} candidate strategies "
        f"(expected max annualised Sharpe under no skill: {inf['expected_max_sr_ann']:.2f}). "
        "Leaky rows are a diagnostic and are not candidates.",
        "",
        _md_table(t["backtest"]),
        "",
        "## 4. Feature stability: univariate AUC before vs during the test period",
        "",
        "Pre-period = the data every model is first trained on. Values crossing 0.5 mean the relationship "
        "changed sign out of sample.",
        "",
        _md_table(feature_stability(cfg).map(lambda v: f"{v:.3f}")),
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps(cfg.to_dict(), indent=2),
        "```",
    ]
    (out_dir / "results.md").write_text("\n".join(md) + "\n")
