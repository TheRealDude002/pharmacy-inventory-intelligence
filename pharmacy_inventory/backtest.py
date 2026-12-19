"""Rolling-origin forecast backtests.

At each origin every combo with at least 90 days of history is forecast for
the next 30 days using data up to the origin only. Each (combo, origin) row
stores additive sums, so any metric can be pooled over any grouping.

Observed-data metrics (always available, used for model selection)
    MAPE       mean |f - y| / y over days with recorded dispensing > 0 (legacy convention)
    MAE        mean |f - y| per day, missing days counted as 0 (legacy convention)
    WAPE_obs   sum |f - y| / sum y over uncensored days only

Ground-truth metrics (synthetic data only; for reporting, never for fitting)
    WAPE_expected     vs the generator's expected demand (lambda)
    WAPE_structural   vs lambda without outbreak/spike shocks (the forecastable part)
    Bias_structural   signed version of the above
    LT_err_true       |forecast - true demand| summed over each combo's lead time
    LT_err_structural the same against structural lambda
    Month_err_true    |forecast - true demand| summed over the 30-day horizon
"""
import numpy as np
import pandas as pd

from . import config
from . import data as D
from .forecast import PanelForecaster


# ---------------------------------------------------------------------------
# Forecasters with a common signature: f(origin, horizon) -> {key: array}
# ---------------------------------------------------------------------------
def new_forecaster(ds, panel, model=None):
    pf = PanelForecaster(D.uncensored_observations(panel), ds.combos, model)
    return lambda origin, horizon: pf.forecast(origin, horizon)


def legacy_forecaster(ds):
    from .legacy import pharma_lib as L
    series = {k: D.zero_filled_series(ds, *k) for k in ds.keys}

    def fc(origin, horizon):
        out = {}
        for k, s in series.items():
            f, _ = L.forecast_combo(s, origin, list(horizon))
            if f is not None:
                out[k] = np.array([f[d] for d in horizon], float)
        return out
    return fc


def statistical_forecasters(ds):
    """SARIMA, Holt-Winters ETS and the category rule that combines them (legacy).

    Returns ``{"sarima": fn, "ets": fn, "mixed": fn}`` sharing one cache, so each
    (method, origin) is fitted once. ``mixed`` is SARIMA for every category except
    antibiotics, which use ETS unless the near-peak guard (guard A) routes them back
    to SARIMA. All three fit the zero-filled series, as the legacy pipeline did.
    """
    from .legacy.forecast_ets import ets_forecast
    from .legacy.forecast_mixed import collapse_guard
    from .legacy.forecast_sarima import sarima_forecast

    series = {k: D.zero_filled_series(ds, *k) for k in ds.keys}
    cache = {}

    def _all(method, origin, horizon):
        key = (method, origin)
        if key not in cache:
            fit = sarima_forecast if method == "sarima" else ets_forecast
            out = {}
            for k, s in series.items():
                if (origin - s.index[0]).days + 1 < config.MIN_HISTORY_DAYS:
                    continue
                f, _ = fit(s, origin, list(horizon))
                out[k] = np.array([f[d] for d in horizon], float)
            cache[key] = out
        return cache[key]

    def mixed(origin, horizon):
        sar = _all("sarima", origin, horizon)
        out = {}
        for k, arr in sar.items():
            if ds.combos.loc[k, "therapeutic_category"] != "Antibiotics":
                out[k] = arr
            elif collapse_guard(series[k], origin)["fireA"]:
                out[k] = arr
            else:
                out[k] = _all("ets", origin, horizon)[k]
        return out

    return {"sarima": lambda o, h: _all("sarima", o, h),
            "ets": lambda o, h: _all("ets", o, h), "mixed": mixed}


def _uncensored_series(panel):
    """{(location, medicine): (dates, y)} of uncensored days, for the naive baselines."""
    u = panel.loc[~panel["censored"]].sort_values("date")
    return {k: (g["date"].to_numpy(), g["dispensed"].to_numpy(float))
            for k, g in u.groupby(["location_id", "medicine_id"])}


def flat_forecaster(panel, window=28):
    """Naive baseline: mean of the last ``window`` uncensored days, held flat."""
    ser = _uncensored_series(panel)

    def fc(origin, horizon):
        o = origin.to_datetime64()
        out = {}
        for k, (d, y) in ser.items():
            y = y[d <= o][-window:]
            out[k] = np.full(len(horizon), y.mean() if len(y) else 0.0)
        return out
    return fc


def weekday_profile_forecaster(panel, window=56):
    """Naive baseline: mean by weekday over the last ``window`` uncensored days."""
    ser = _uncensored_series(panel)

    def fc(origin, horizon):
        o = origin.to_datetime64()
        dow_h = pd.DatetimeIndex(horizon).dayofweek.to_numpy()
        out = {}
        for k, (d, y) in ser.items():
            m = d <= o
            dd, yy = pd.DatetimeIndex(d[m][-window:]).dayofweek.to_numpy(), y[m][-window:]
            overall = yy.mean() if len(yy) else 0.0
            prof = np.array([yy[dd == w].mean() if (dd == w).any() else overall for w in range(7)])
            out[k] = prof[dow_h]
        return out
    return fc


def oracle_forecaster(truth, column):
    t = truth.set_index(["location_id", "medicine_id", "date"])[column].sort_index()

    def fc(origin, horizon):
        out = {}
        for (loc, med) in t.index.droplevel(2).unique():
            out[(loc, med)] = t.loc[(loc, med)].reindex(horizon).to_numpy(float)
        return out
    return fc


# ---------------------------------------------------------------------------
# Running and scoring
# ---------------------------------------------------------------------------
def scoring_table(panel, truth=None):
    p = panel.set_index(["location_id", "medicine_id", "date"])[
        ["dispensed", "censored"]].sort_index()
    if truth is not None:
        t = truth.set_index(["location_id", "medicine_id", "date"])[
            ["expected_demand", "expected_demand_structural", "true_demand"]]
        p = p.join(t, how="left")
    return p


def run(forecast_fn, ds, panel, origins, truth=None, horizon_days=None, label=""):
    H = config.HORIZON_DAYS if horizon_days is None else horizon_days
    table = scoring_table(panel, truth)
    has_truth = truth is not None
    rows = []
    for o in origins:
        hz = pd.date_range(o + pd.Timedelta(days=1), periods=H, freq="D")
        fcs = forecast_fn(o, hz)
        for key, combo in ds.combos.iterrows():
            if (o - combo["first_date"]).days + 1 < config.MIN_HISTORY_DAYS:
                continue
            f = fcs.get(key)
            if f is None:
                continue
            f = np.asarray(f, float)
            sub = table.loc[key].reindex(hz)
            y = sub["dispensed"].fillna(0).to_numpy(float)
            cen = sub["censored"].fillna(True).to_numpy(bool)
            L = int(combo["lead_time_days"])
            P = L + config.REVIEW_PERIOD_DAYS
            pos = y > 0
            unc = ~cen
            r = dict(origin=o, location_id=key[0], medicine_id=key[1],
                     therapeutic_category=combo["therapeutic_category"], lead_time_days=L,
                     n_days=len(f), ape_sum=float((np.abs(f[pos] - y[pos]) / y[pos]).sum()),
                     ape_n=int(pos.sum()), ae0=float(np.abs(f - y).sum()),
                     ae_unc=float(np.abs(f[unc] - y[unc]).sum()), y_unc=float(y[unc].sum()),
                     F_P=float(f[:P].sum()), A_P=float(y[:P].sum()), cens_P=int(cen[:P].sum()),
                     F_L=float(f[:L].sum()), F_30=float(f.sum()), A_30=float(y.sum()),
                     cens_30=int(cen.sum()))
            if has_truth:
                lam = sub["expected_demand"].to_numpy(float)
                ls = sub["expected_demand_structural"].to_numpy(float)
                yt = sub["true_demand"].to_numpy(float)
                r.update(ae_lam=float(np.abs(f - lam).sum()), lam=float(lam.sum()),
                         ae_s=float(np.abs(f - ls).sum()), s=float(ls.sum()),
                         b_s=float((f - ls).sum()),
                         lt_ae_true=abs(f[:L].sum() - yt[:L].sum()), lt_true=float(yt[:L].sum()),
                         lt_ae_s=abs(f[:L].sum() - ls[:L].sum()), lt_s=float(ls[:L].sum()),
                         m_ae_true=abs(f.sum() - yt.sum()), m_true=float(yt.sum()),
                         D_P_true=float(yt[:P].sum()), D_L_true=float(yt[:L].sum()))
            rows.append(r)
    out = pd.DataFrame(rows)
    if label:
        out.insert(0, "model", label)
    return out


def summarize(r: pd.DataFrame) -> dict:
    if r.empty:
        return {}
    m = dict(n_forecasts=int(len(r)),
             MAPE=100 * r.ape_sum.sum() / r.ape_n.sum(),
             MAE=r.ae0.sum() / r.n_days.sum(),
             WAPE_obs=100 * r.ae_unc.sum() / r.y_unc.sum())
    if "ae_s" in r:
        m.update(WAPE_expected=100 * r.ae_lam.sum() / r.lam.sum(),
                 WAPE_structural=100 * r.ae_s.sum() / r.s.sum(),
                 Bias_structural=100 * r.b_s.sum() / r.s.sum(),
                 LT_err_true=100 * r.lt_ae_true.sum() / r.lt_true.sum(),
                 LT_err_structural=100 * r.lt_ae_s.sum() / r.lt_s.sum(),
                 Month_err_true=100 * r.m_ae_true.sum() / r.m_true.sum())
    return m


def period_of(origins: pd.Series) -> pd.Series:
    return np.where(origins < config.SELECTION_CUTOFF, "development (Jan-Aug)",
                    "holdout (Sep-Dec)")


def summary_table(rows: pd.DataFrame) -> pd.DataFrame:
    """model x period (development / holdout / all) metric table."""
    out = []
    for model, g in rows.groupby("model", sort=False):
        per = period_of(g["origin"])
        for name, sub in [("development (Jan-Aug)", g[per == "development (Jan-Aug)"]),
                          ("holdout (Sep-Dec)", g[per == "holdout (Sep-Dec)"]),
                          ("all origins", g)]:
            out.append(dict(model=model, period=name, **summarize(sub)))
    return pd.DataFrame(out)


def grouped_table(rows: pd.DataFrame, by) -> pd.DataFrame:
    out = []
    for keys, g in rows.groupby(["model"] + list(by), sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        out.append(dict(zip(["model"] + list(by), keys), **summarize(g)))
    return pd.DataFrame(out)
