import pytest
import numpy as np
import pandas as pd

from pharmacy_inventory import config
from pharmacy_inventory import data as D
from pharmacy_inventory.forecast import (DemandForecaster, find_level_shifts, flag_surges,
                                         irls_poisson)


def test_dataset_shape(ds):
    assert len(ds.combos) == 81 and len(ds.batches) == 2115


def test_missing_days_are_censored_not_zero_demand(panel):
    assert panel["missing"].any()
    assert panel.loc[panel["missing"], "censored"].all()
    assert not D.uncensored_observations(panel)["y"].isna().any()


def test_batch_on_hand_is_never_negative(ds):
    assert (D.batch_on_hand(ds, config.AS_OF) >= 0).all()


def test_pack_size_divides_every_receipt(ds):
    packs = D.pack_sizes(ds.batches)
    for r in ds.batches.itertuples():
        assert r.quantity_received % packs[r.medicine_id] == 0


def test_irls_recovers_poisson_coefficients():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(20000), rng.normal(size=20000)])
    y = rng.poisson(np.exp(X @ np.array([1.0, 0.5])))
    assert np.allclose(irls_poisson(X, y.astype(float)), [1.0, 0.5], atol=0.03)


def test_surge_detector_flags_a_burst_but_not_a_level_shift():
    d = pd.date_range("2025-01-01", periods=200)
    mu = np.full(200, 50.0)
    y = mu.copy(); y[80:90] *= 2.0
    flagged = flag_surges(d, y, mu)
    assert flagged[82:88].all() and not flagged[:60].any()
    y2 = mu.copy(); y2[60:] *= 2.0                           # 140-day run: a shift, not a surge
    assert not flag_surges(d, y2, mu).any()


def test_level_shift_detector_finds_a_step():
    Fw = np.full(40, 350.0)
    Yw = Fw.copy(); Yw[22:] *= 0.5
    assert find_level_shifts(Yw, Fw, penalty=10.0) == [22]
    assert find_level_shifts(Fw.copy(), Fw, penalty=10.0) == []


def test_forecaster_recovers_a_known_weekly_and_seasonal_pattern():
    rng = np.random.default_rng(3)
    dates = pd.date_range("2024-01-01", "2025-06-30")
    profile = np.array([1.2, 1.1, 1.0, 1.0, 0.9, 0.5, 0.4])
    wk = profile[np.asarray(dates.dayofweek)]
    lam = 100 * wk * (1 + 0.3 * np.sin(2 * np.pi * np.asarray(dates.dayofyear) / 365.25))
    obs = pd.DataFrame({"location_id": "L1", "date": dates, "y": rng.poisson(lam).astype(float)})
    origin = dates[-1]
    horizon = pd.date_range(origin + pd.Timedelta(days=1), periods=30)
    fc, _ = DemandForecaster().forecast_medicine(obs, ["L1"], origin, horizon)
    truth = 100 * profile[np.asarray(horizon.dayofweek)] * (
        1 + 0.3 * np.sin(2 * np.pi * np.asarray(horizon.dayofyear) / 365.25))
    assert np.abs(fc["L1"] - truth).sum() / truth.sum() < 0.08


# --------------------------------------------------------------------------- partial pooling
def test_prior_penalty_pulls_coefficients_towards_the_prior():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(300), rng.normal(size=300)])
    y = rng.poisson(np.exp(X @ np.array([1.0, 0.5]))).astype(float)
    free = irls_poisson(X, y)
    pulled = irls_poisson(X, y, prior=(np.array([0.0, 0.0]), np.array([0.0, 1e7])))
    assert abs(free[1] - 0.5) < 0.2
    assert abs(pulled[1]) < 1e-3              # a huge penalty pins the slope to the prior (0)
    assert abs(pulled[0] - free[0]) > 0.05    # the unpenalised intercept compensates


def _seasonal_medicine(rng, loc, dates, scale):
    day = np.asarray(dates.dayofyear)
    wk = np.array([1.2, 1.1, 1.0, 1.0, 0.9, 0.5, 0.4])[np.asarray(dates.dayofweek)]
    lam = scale * wk * (1 + 0.5 * np.sin(2 * np.pi * day / 365.25))
    return pd.DataFrame({"location_id": loc, "date": dates, "y": rng.poisson(lam).astype(float)})


def test_category_pooling_helps_a_series_with_short_history():
    rng = np.random.default_rng(11)
    long_dates = pd.date_range("2024-01-01", "2025-06-30")
    short_dates = pd.date_range("2025-03-15", "2025-06-30")          # about 3.5 months
    origin = pd.Timestamp("2025-06-30")
    horizon = pd.date_range(origin + pd.Timedelta(days=1), periods=90)
    day = np.asarray(horizon.dayofyear)
    wk = np.array([1.2, 1.1, 1.0, 1.0, 0.9, 0.5, 0.4])[np.asarray(horizon.dayofweek)]
    truth = 60 * wk * (1 + 0.5 * np.sin(2 * np.pi * day / 365.25))
    errs = {True: [], False: []}
    for seed in range(6):
        rng = np.random.default_rng(seed)
        sibling = _seasonal_medicine(rng, "A", long_dates, 100)
        target = _seasonal_medicine(rng, "B", short_dates, 60)
        for pooled in (True, False):
            m = DemandForecaster(pooling_strength=5000.0 if pooled else 0.0)
            prior = m.category_prior({"M1": sibling, "M2": target}) if pooled else None
            fc, _ = m.forecast_medicine(target, ["B"], origin, horizon, prior=prior)
            errs[pooled].append(np.abs(fc["B"] - truth).sum() / truth.sum())
    assert np.mean(errs[True]) < np.mean(errs[False])


def test_pooling_off_means_the_prior_is_ignored():
    rng = np.random.default_rng(2)
    dates = pd.date_range("2024-01-01", "2025-03-31")
    obs = _seasonal_medicine(rng, "A", dates, 80)
    horizon = pd.date_range("2025-04-01", periods=14)
    off = DemandForecaster(pooling_strength=0.0)
    a, _ = off.forecast_medicine(obs, ["A"], dates[-1], horizon, prior=np.ones(15))
    b, _ = off.forecast_medicine(obs, ["A"], dates[-1], horizon, prior=None)
    assert np.allclose(a["A"], b["A"])


# --------------------------------------------------------------------------- fast level-change detection
FAST = dict(tail_z=3.5, tail_min_days_up=999, tail_rebound_fast=True)
WK = np.array([1.2, 1.1, 1.0, 1.0, 0.9, 0.6, 0.5])


def _medicine(seed, level_of_day, n=720):
    """Location A follows ``level_of_day``; B, C, D are stable siblings that pin the shared shape."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n)
    wk = WK[np.asarray(dates.dayofweek)]
    frames = []
    for loc in "ABCD":
        lv = np.array([level_of_day(i) if loc == "A" else 100.0 for i in range(n)])
        frames.append(pd.DataFrame({"location_id": loc, "date": dates, "y": rng.poisson(lv * wk).astype(float)}))
    return pd.concat(frames, ignore_index=True), dates


def _forecast_ratio(obs, dates, origin_idx, true_level, **params):
    """Mean forecast for location A over the next 30 days as a share of the true level."""
    origin = dates[origin_idx]
    hz = pd.date_range(origin + pd.Timedelta(days=1), periods=30)
    hw = WK[np.asarray(hz.dayofweek)]
    params = {"tail_z": 0.0, **params}                           # default here: fast test off
    fc, _ = DemandForecaster(pooling_strength=0.0, **params).forecast_medicine(
        obs[obs["date"] <= origin], list("ABCD"), origin, hz)
    return float(fc["A"].sum() / (true_level * hw.sum()))


def test_fast_test_picks_up_a_drop_within_a_week():
    # origin 6 days after a 60% drop, before the weekly shift detector has anything to work with
    obs, dates = _medicine(1, lambda i: 100.0 if i < 650 else 40.0)
    slow = _forecast_ratio(obs, dates, 655, 40.0)
    fast = _forecast_ratio(obs, dates, 655, 40.0, **FAST)
    assert slow > 2.0                                            # the baseline model still forecasts the old level
    assert fast < 1.4                                            # the fast test has largely corrected it


def test_fast_test_does_not_chase_an_outbreak():
    # a 25-day +80% outbreak that is still running at the origin
    obs, dates = _medicine(2, lambda i: 100.0 * (1.8 if 680 <= i < 705 else 1.0))
    off = _forecast_ratio(obs, dates, 704, 100.0)
    fast = _forecast_ratio(obs, dates, 704, 100.0, **FAST)
    assert fast == pytest.approx(off, rel=1e-9)                  # rises are not accepted early


def test_fast_test_is_inert_when_nothing_changes():
    obs, dates = _medicine(3, lambda i: 100.0)
    for idx in (500, 600, 700):
        assert _forecast_ratio(obs, dates, idx, 100.0, **FAST) == pytest.approx(
            _forecast_ratio(obs, dates, idx, 100.0), rel=0.02)


def test_fast_test_picks_up_a_recovery_after_a_drop():
    # demand falls by 60% for 150 days, then returns; origin is 12 days after the recovery
    obs, dates = _medicine(4, lambda i: 40.0 if 400 <= i < 550 else 100.0, n=600)
    slow = _forecast_ratio(obs, dates, 561, 100.0)
    fast = _forecast_ratio(obs, dates, 561, 100.0, **FAST)
    assert slow < 0.7                                            # baseline is still stuck near the low level
    assert fast > 0.85


SUSTAINED = dict(tail_z=3.5, tail_min_days_up=28, tail_rebound_fast=True, tail_rise_sustained=True)


def test_sustained_rise_rule_accepts_a_lasting_rise_but_not_an_outbreak():
    # +80% for 28 days and still running: a lasting rise the weekly detector has not yet confirmed
    obs, dates = _medicine(5, lambda i: 100.0 * (1.8 if i >= 665 else 1.0))
    off = _forecast_ratio(obs, dates, 692, 180.0)
    on = _forecast_ratio(obs, dates, 692, 180.0, **SUSTAINED)
    assert off < 0.75 and on > 0.85                              # accepted early
    # a 20-day outbreak that has just ended is not mistaken for a lasting rise
    obs, dates = _medicine(6, lambda i: 100.0 * (1.8 if 660 <= i < 680 else 1.0))
    off = _forecast_ratio(obs, dates, 682, 100.0)
    on = _forecast_ratio(obs, dates, 682, 100.0, **SUSTAINED)
    assert on == pytest.approx(off, rel=1e-9)


def test_sustained_rise_rule_is_off_by_default():
    assert config.FORECAST_PARAMS["tail_rise_sustained"] is False
    assert config.FORECAST_PARAMS["tail_min_days_up"] >= 999
