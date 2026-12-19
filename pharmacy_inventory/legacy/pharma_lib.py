#!/usr/bin/env python3
"""Shared library for the Pharmacy Inventory Intelligence features.

Read-only access to the synthetic pharmacy inventory dataset
(inventory_daily.csv, batch_summary.csv, demand_daily.csv).
Nothing in this module ever writes to the dataset.
"""
import os
from pathlib import Path
from datetime import date, timedelta
from math import gcd

import numpy as np
import pandas as pd

# Dataset folder (must contain the three CSVs) and output folder can be
# overridden: PHARMA_DATA_DIR / PHARMA_OUT_DIR environment variables.
_PKG = Path(__file__).resolve().parents[2]
DATA_DIR = os.environ.get("PHARMA_DATA_DIR", str(_PKG / "data"))
OUT_DIR = os.environ.get("PHARMA_OUT_DIR", str(_PKG / "outputs" / "legacy"))

ASOF = pd.Timestamp("2025-12-31")          # dataset end = "today" for current-state features
TRAIN_END_EVAL = pd.Timestamp("2025-12-01")  # forecasting train cutoff for the holdout eval
EVAL_START = pd.Timestamp("2025-12-02")     # held-out test window (last 30 days of data)
FWD_START = pd.Timestamp("2026-01-01")      # forward forecast horizon start
FWD_END = pd.Timestamp("2026-01-30")        # forward forecast horizon end (30 days)

MIN_FORECAST_HISTORY = 90                  # min days between first_recorded_date and train cutoff
WEEKDAY_WINDOW = 70                        # days used to estimate weekday factors
LEVEL_WINDOW = 28                          # days used for the robust level estimate
SAFETY_STOCK_FRAC = 0.20                   # safety stock = 20% of lead-time demand
LOW_STOCK_DAYS = 21.0                      # receiver "running low" trigger: < ~3 weeks
                                           # of cover (above the max lead time, 21d)
FILL_TARGET_DAYS = 21.0                    # receiver refill target (days of demand)
LONG_WINDOW_NOTE_DAYS = 180                # overstock windows longer than this get a caveat


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_all():
    inv = pd.read_csv(f"{DATA_DIR}/inventory_daily.csv",
                      parse_dates=["date", "expiry_date", "first_recorded_date"])
    bs = pd.read_csv(f"{DATA_DIR}/batch_summary.csv",
                     parse_dates=["arrival_date", "expiry_date", "first_row_date", "last_row_date"])
    dd = pd.read_csv(f"{DATA_DIR}/demand_daily.csv", parse_dates=["date"])

    inv = inv.sort_values(["batch_id", "date"], kind="stable").reset_index(drop=True)
    inv["cum_disp"] = inv.groupby("batch_id")["quantity_dispensed"].cumsum()

    # observed ordering multiple per medicine (GCD of receipt quantities)
    pack = {}
    for med, g in bs.groupby("medicine_id")["quantity_received"]:
        p = 0
        for x in sorted(set(int(v) for v in g)):
            p = gcd(p, x)
        pack[med] = p
    return inv, bs, dd, pack


def combo_first_dates(inv):
    """first_recorded_date per (location_id, medicine_id)."""
    return inv.groupby(["location_id", "medicine_id"])["first_recorded_date"].min()


def combo_lead_times(inv):
    return inv.groupby(["location_id", "medicine_id"])["lead_time_days"].first()


def combo_names(bs):
    """(location_id, medicine_id) -> (location_name, medicine_name, category)."""
    d = (bs.groupby(["location_id", "medicine_id"])
           .agg(location_name=("location_name", "first"),
                medicine_name=("medicine_name", "first"),
                therapeutic_category=("therapeutic_category", "first")))
    return d


def combo_series(dd, loc, med, first_date, end_date):
    """Daily recorded dispensed for a combo, missing combo-days filled with 0
    (a missing combo-day in demand_daily means zero stock that day, per the
    dataset's validator)."""
    sub = dd[(dd["location_id"] == loc) & (dd["medicine_id"] == med)]
    s = sub.set_index("date")["quantity_dispensed"].sort_index()
    idx = pd.date_range(first_date, end_date, freq="D")
    return s.reindex(idx, fill_value=0)


# ---------------------------------------------------------------------------
# Batch state reconstruction (robust to the documented dropped-row gaps:
# on_hand = quantity_received - cumulative dispensed through the date)
# ---------------------------------------------------------------------------
def batch_onhand_asof(inv, bs, asof):
    """Series batch_id -> reconstructed quantity_on_hand at end of `asof`."""
    sub = inv[inv["date"] <= asof]
    last = sub.groupby("batch_id")["cum_disp"].last()
    oh = bs.set_index("batch_id")["quantity_received"] - last.reindex(bs["batch_id"]).fillna(0).to_numpy()
    return pd.Series(oh.to_numpy(), index=bs["batch_id"].to_numpy()).clip(lower=0)


def active_batches_at(bs, onhand, asof):
    """Batches with stock at end of `asof`: arrival <= asof < expiry and on_hand > 0."""
    m = (bs["arrival_date"] <= asof) & (bs["expiry_date"] > asof)
    b = bs[m].copy()
    b["quantity_on_hand"] = onhand.reindex(b["batch_id"]).to_numpy()
    b = b[b["quantity_on_hand"] > 0].copy()
    return b


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------
def confidence_label(history_days):
    if history_days >= 365:
        return "High confidence"
    if history_days >= 90:
        return "Medium confidence"
    return "Low confidence"


def history_days(combo_first, loc, med, asof):
    """history_days_available = as_of_date - first_recorded_date (days)."""
    return int((asof - combo_first.loc[(loc, med)]).days)


# ---------------------------------------------------------------------------
# Forecast model (Feature 2)
#
# weekday profile x robust recent level x last-year seasonal lift.
# - weekday factors: multiplicative, estimated from the full recorded history,
#   shrunk toward 1.0 for sparse days of week.
# - level: winsorized mean (90th pct) of the last 28 weekday-deseasonalized
#   days; when a stockout is detected (>=5 zero-stock days in the last 28 --
#   a missing combo-day means zero stock), the level uses the nonzero days of
#   the last 90 instead, so supply-constrained zeros do not masquerade as
#   demand collapse (censored-demand handling).
# - seasonal lift: for each forecast date, the ratio of last year's
#   deseasonalized demand in a 7-day window centered 364 days back to the
#   56 days before that window, clamped to [0.5, 2.0]; the lift trajectory is
#   smoothed over 7 days and shrunk toward 1.0 in proportion to the combo's
#   measured seasonal strength (flat medicines get ~no lift, so the lift adds
#   signal rather than noise); 1.0 when no full prior-year window exists.
# ---------------------------------------------------------------------------
def _weekday_factors(hist):
    overall = float(hist.mean())
    if overall <= 0:
        return {d: 1.0 for d in range(7)}
    f = {}
    for dow in range(7):
        vals = hist[hist.index.dayofweek == dow]
        s, c = float(vals.sum()), len(vals)
        v = (s + 0.5) / (c * overall + 0.5)
        f[dow] = float(np.clip(v, 0.2, 2.5))
    return f


def _deseasonalized(hist, f):
    return pd.Series([v / f[d.dayofweek] for d, v in hist.items()], index=hist.index)


def _winsorized_mean(x, q=0.90):
    if len(x) == 0:
        return 0.0
    cap = float(np.quantile(x, q))
    return float(np.minimum(x, cap).mean())


def _stockout_detected(hist):
    last28 = hist.iloc[-28:]
    return bool((last28 == 0).sum() >= 5)


def _seasonal_strength(des):
    """0..~1.5 measured from the combo's own history: max monthly
    deseasonalized mean over the median monthly mean."""
    if len(des) < 180:
        return 0.0
    m = des.groupby(des.index.to_period("M")).mean()
    if len(m) < 6 or m.median() <= 0:
        return 0.0
    return float(np.clip(m.max() / m.median() - 1.0, 0.0, 1.5))


def _seasonal_lift_raw(hist, f, target):
    ly = target - pd.Timedelta(days=364)
    a_lo, a_hi = ly - pd.Timedelta(days=3), ly + pd.Timedelta(days=3)
    b_hi = a_lo - pd.Timedelta(days=1)
    b_lo = b_hi - pd.Timedelta(days=55)
    wa = hist[(hist.index >= a_lo) & (hist.index <= a_hi)]
    wb = hist[(hist.index >= b_lo) & (hist.index <= b_hi)]
    if len(wa) < 5 or len(wb) < 40:
        return None

    def wadj(h):
        den = sum(f[d.dayofweek] for d in h.index)
        return float(h.sum()) / den if den > 0 else None

    A, B = wadj(wa), wadj(wb)
    if A is None or B is None or B <= 0:
        return None
    return float(np.clip(A / B, 0.5, 2.0))


def forecast_combo(hist, train_end, horizon):
    """Return (dict date->forecast, error_string_or_None).

    `hist` is the 0-filled daily recorded-dispensed series; only values up to
    `train_end` (inclusive) are used. `horizon` is a list of forecast dates,
    all strictly after train_end.
    """
    first = hist.index[0]
    if (train_end - first).days + 1 < MIN_FORECAST_HISTORY:
        return None, (f"insufficient history: {(train_end - first).days + 1}d < "
                      f"{MIN_FORECAST_HISTORY}d")
    h = hist[hist.index <= train_end]
    assert len(h) > 0
    f = _weekday_factors(h)
    des = _deseasonalized(h, f)
    amp = _seasonal_strength(des)
    if _stockout_detected(h):
        pool = des.iloc[-90:]
        pool = pool[pool > 0]
        if len(pool) < 14:
            pool = des.iloc[-180:]
            pool = pool[pool > 0]
    else:
        pool = des.iloc[-LEVEL_WINDOW:]
    lvl = _winsorized_mean(pool.to_numpy())
    lifts = [_seasonal_lift_raw(h, f, d) for d in horizon]
    if amp >= 0.10 and any(x is not None for x in lifts):
        ls = pd.Series([x if x is not None else np.nan for x in lifts])
        ls = ls.interpolate(limit_direction="both").fillna(1.0)
        ls = ls.rolling(7, center=True, min_periods=1).mean()   # smooth trajectory
        w = float(np.clip(amp / 0.30, 0.0, 1.0))                # shrink by strength
        lifts = [1.0 + w * (v - 1.0) for v in ls]
    else:
        lifts = [1.0] * len(horizon)
    fc = {}
    for d, r in zip(horizon, lifts):
        fc[d] = max(0.0, lvl * f[d.dayofweek] * r)
    return fc, None


def nonzero_demand_rate(hist, days=90):
    """Mean recorded dispensed over days WITH stock in the last `days` days
    (used as the stockout-adjusted operational demand rate)."""
    pool = hist.iloc[-days:]
    pool = pool[pool > 0]
    return float(pool.mean()) if len(pool) else 0.0


def eval_errors(actual, fc):
    """MAE over all days; MAPE over days with actual > 0 (standard MAPE
    convention; zero-actual days are excluded and counted separately)."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(fc, dtype=float)
    err = np.abs(p - a)
    mae = float(err.mean())
    pos = a > 0
    mape = float((err[pos] / a[pos]).mean()) * 100 if pos.any() else float("nan")
    return mae, mape, int((~pos).sum())


# ---------------------------------------------------------------------------
# Expiry tiers (Feature 1)
# ---------------------------------------------------------------------------
def alert_tier(days_to_expiry):
    if days_to_expiry <= 0:
        return "0-day / Critical"
    if days_to_expiry <= 30:
        return "30-day / Act Now"
    if days_to_expiry <= 60:
        return "60-day / Watch"
    return "Normal"
