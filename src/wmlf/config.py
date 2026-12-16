"""Experiment configuration.

Every free parameter of the study lives here, is fixed *before* any out-of-sample
result is seen, and is written next to the results so a run can be reproduced
exactly. Changing a value after looking at OOS performance is a new trial and
must be counted in the deflated-Sharpe trial count (see ``n_trials_extra``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Config:
    # --- universe -----------------------------------------------------------
    assets: tuple[str, ...] = ("sp500", "nasdaq")
    use_vix: bool = True

    # --- volatility & labels ---------------------------------------------------
    vol_span: int = 50            # EWMA span (days) for daily return volatility
    horizon: int = 10             # vertical barrier (trading days)
    pt_mult: float = 1.0          # upper barrier = pt_mult * sigma_t * sqrt(horizon)
    sl_mult: float = 1.0          # lower barrier = sl_mult * sigma_t * sqrt(horizon)

    # --- wavelets ----------------------------------------------------------------
    wavelet: str = "db4"          # Daubechies-4: compact support, 4 vanishing moments
    window: int = 256             # trailing window for every causal transform
    spectrum_levels: int = 5      # MODWT scales 2-4d ... 32-64d
    mra_levels: int = 5           # multi-resolution components of log price
    denoise_levels: int = 4
    threshold: str = "universal"  # 'universal' (VisuShrink) or 'bayes' (BayesShrink)
    extension_mode: str = "symmetric"

    # --- validation ----------------------------------------------------------------
    first_test_year: int = 2006   # walk-forward: retrain every Jan 1, test that year
    last_test_year: int = 2018
    inner_splits: int = 5         # purged k-fold for hyper-parameter selection
    embargo_pct: float = 0.01     # embargo after each inner test fold (share of sample)

    # --- portfolio construction --------------------------------------------------
    target_vol: float = 0.10      # annualised ex-ante volatility target
    max_leverage: float = 2.0
    cost_bps: float = 2.0         # cost per unit of turnover (index futures + slippage)
    execution_lag: int = 1        # days between signal close and execution close

    # --- inference -----------------------------------------------------------------
    n_trials_extra: int = 0       # add any variants tried outside this config
    bootstrap_reps: int = 2000
    bootstrap_block: int = 20
    seed: int = 7

    model_names: tuple[str, ...] = ("logit", "lgbm")
    feature_sets: tuple[str, ...] = ("classic", "classic+wavelet", "leaky_wavelet")
    diagnostic_sets: tuple[str, ...] = field(default=("leaky_wavelet",))

    def to_dict(self) -> dict:
        return asdict(self)
