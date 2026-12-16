"""The central correctness guarantee: a feature at date t never changes when data
after t changes. Tested by truncation and by perturbing the future."""
import numpy as np
import pandas as pd
import pytest

from wmlf.features import build_feature_sets, classic_features, wavelet_features

CUTS = [400, 700, 1000]


def _perturb_after(df: pd.DataFrame, cut: int) -> pd.DataFrame:
    out = df.copy()
    shock = np.exp(np.random.default_rng(cut).normal(0, 0.05, len(df) - cut).cumsum())
    for c in ("open", "high", "low", "close"):
        out.iloc[cut:, out.columns.get_loc(c)] *= shock
    out.iloc[cut:, out.columns.get_loc("volume")] *= 3.0
    return out


@pytest.mark.parametrize("cut", CUTS)
def test_causal_features_ignore_the_future(ohlcv, vix, cfg, cut):
    full = build_feature_sets(ohlcv, vix, cfg)["classic+wavelet"]
    trunc = build_feature_sets(ohlcv.iloc[:cut], vix.iloc[:cut], cfg)["classic+wavelet"]
    pd.testing.assert_frame_equal(full.iloc[:cut], trunc, check_exact=False, rtol=1e-9, atol=1e-12)

    shocked = build_feature_sets(_perturb_after(ohlcv, cut), vix, cfg)["classic+wavelet"]
    pd.testing.assert_frame_equal(full.iloc[:cut], shocked.iloc[:cut], check_exact=False, rtol=1e-9, atol=1e-12)


def test_leaky_features_do_see_the_future(ohlcv, cfg):
    """Documents the bug the causal implementation avoids."""
    cut = 700
    leaky = wavelet_features(ohlcv, cfg, causal=False)
    leaky_shocked = wavelet_features(_perturb_after(ohlcv, cut), cfg, causal=False)
    diff = (leaky.iloc[:cut] - leaky_shocked.iloc[:cut]).abs()
    assert diff[["wv_trend_dev", "wv_mra_d1"]].iloc[cut - 20 : cut].max().max() > 1e-3


def test_feature_values_are_finite_after_warmup(ohlcv, vix, cfg):
    f = classic_features(ohlcv, vix, cfg).join(wavelet_features(ohlcv, cfg))
    tail = f.iloc[cfg.window + 10 :]
    assert np.isfinite(tail.to_numpy()).all()
