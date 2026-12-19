"""Forecast-error calibration and demand quantiles.

Demand over a window is modelled as negative binomial with mean F (the sum
of the daily forecasts) and variance F + c*F^2. The first term is
day-to-day Poisson noise; ``c`` is the squared relative forecast error
(level misses, unforeseen surges). ``c`` is estimated per therapeutic
category by the method of moments from rolling-origin backtests, using only
observed, fully uncensored windows (no ground truth):

    c = max(c_min, sum((A - F)^2 - F) / sum(F^2))

where A is observed demand over the window.
"""
import numpy as np
import pandas as pd
from scipy import stats

C_MIN = 0.0005  # never assume a forecast is better than ~2% relative error


def window_errors(backtest_rows: pd.DataFrame, window_col: str = "window_days") -> pd.DataFrame:
    """Keep windows that were fully observed (no censored day)."""
    return backtest_rows.loc[backtest_rows["window_censored_days"] == 0]


def estimate_dispersion(windows: pd.DataFrame, by="therapeutic_category") -> dict:
    """{category: c, "ALL": c} from columns A (observed) and F (forecast)."""
    def est(g):
        A, F = g["A"].to_numpy(float), g["F"].to_numpy(float)
        if len(A) < 20 or F.sum() <= 0:
            return None
        return max(C_MIN, float(np.sum((A - F) ** 2 - F) / np.sum(F ** 2)))
    out = {"ALL": est(windows)}
    for k, g in windows.groupby(by):
        v = est(g)
        out[k] = out["ALL"] if v is None else v
    return out


def nb_quantile(mean, c, q):
    """q-quantile of a negative binomial with the given mean and variance mean + c*mean^2."""
    mean = float(mean)
    if mean <= 0:
        return 0.0
    if c <= 1e-9:
        return float(stats.poisson.ppf(q, mean))
    n = 1.0 / c
    return float(stats.nbinom.ppf(q, n, n / (n + mean)))


def gamma_params(mean, c):
    var = mean + c * mean ** 2
    return mean ** 2 / var, var / mean  # shape, scale


def expected_shortfall_below(x, mean, c):
    """E[(x - D)+] for D ~ Gamma(mean, var = mean + c mean^2) (vectorised)."""
    scalar = np.ndim(x) == 0 and np.ndim(mean) == 0
    x, mean = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)),
                                  np.atleast_1d(np.asarray(mean, float)))
    out = np.maximum(x, 0.0).copy()          # mean == 0 -> D == 0
    m = mean > 0
    if m.any():
        k, th = gamma_params(mean[m], c)
        xm = np.maximum(x[m], 0.0)
        out[m] = xm * stats.gamma.cdf(xm, k, scale=th) - k * th * stats.gamma.cdf(xm, k + 1, scale=th)
    out = np.maximum(out, 0.0)
    return float(out[0]) if scalar else out


def prob_below(x, mean, c):
    """P(D < x) under the same gamma approximation."""
    scalar = np.ndim(x) == 0 and np.ndim(mean) == 0
    x, mean = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)),
                                  np.atleast_1d(np.asarray(mean, float)))
    out = np.where(x > 0, 1.0, 0.0)
    m = mean > 0
    if m.any():
        k, th = gamma_params(mean[m], c)
        out[m] = stats.gamma.cdf(np.maximum(x[m], 0.0), k, scale=th)
    return float(out[0]) if scalar else out
