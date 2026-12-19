#!/usr/bin/env python3
"""Holt-Winters (ETS) forecaster, legacy baseline.

Additive damped trend with additive weekly seasonality (statsmodels
``ExponentialSmoothing``, estimated initialisation, clipped at zero). One
global configuration for every combination, no per-series tuning. If the fit
fails it falls back to a trailing 28-day weekday profile, then a flat 28-day
mean.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def _wp4_fallback(h, horizon):
    """Trailing 28-day weekday-profile fallback (used only if the ETS fit fails)."""
    tail = h.values[-28:]
    prof = {wd: tail[i::7].mean() for i, wd in
            enumerate(range((len(h) - 28) % 7, (len(h) - 28) % 7 + 7))}
    order = list(prof.values())
    last_wd = h.index[-1].weekday()
    fc = []
    for k in range(1, len(horizon) + 1):
        wd = (last_wd + k) % 7
        fc.append(order[wd])
    return np.array(fc)


def ets_forecast(hist, train_end, horizon):
    """ETS forecast; returns (dict date->fc, config_used)."""
    h = hist[hist.index <= train_end]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(
                np.maximum(h.to_numpy(), 0.0), trend="add", damped_trend=True,
                seasonal="add", seasonal_periods=7,
                initialization_method="estimated").fit(optimized=True)
        pred = np.maximum(np.asarray(fit.forecast(len(horizon))), 0.0)
        return dict(zip(horizon, pred)), "ets-hw"
    except Exception:
        pred = np.maximum(_wp4_fallback(h, horizon), 0.0)
        return dict(zip(horizon, pred)), "fallback-wp4"


def flat28(hist, train_end, horizon):
    h = hist[hist.index <= train_end]
    lvl = float(h.iloc[-28:].mean())
    return {d: max(0.0, lvl) for d in horizon}
