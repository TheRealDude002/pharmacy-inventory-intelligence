#!/usr/bin/env python3
"""SARIMA forecaster, legacy baseline.

SARIMAX with weekly seasonality, one global configuration for every combination
(no per-series tuning), fitted on the zero-filled daily series:

    Config A (primary):   order=(1,0,1), seasonal_order=(1,1,1,7), trend="c"
    Config B (fallback):  order=(1,1,1), seasonal_order=(1,0,1,7), trend="c"
    Config C (last resort): flat 28-day mean, flagged

Selection is mechanical per combination: try A; if the fit raises or does not
converge, try B; then C. Forecasts are clipped at zero.

Evaluation: train through 2025-12-01 and test 2025-12-02..2025-12-31 (the last
30 days), for combinations with at least 90 days of history. MAE is taken over
all days and MAPE over days with actual demand > 0.

Run with ``python -m pharmacy_inventory.legacy.forecast_sarima``.
"""
import os
import sys
import time
import warnings


import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .pharma_lib import (ASOF, EVAL_START, MIN_FORECAST_HISTORY, OUT_DIR,
                        TRAIN_END_EVAL, combo_first_dates, combo_names,
                        combo_series, eval_errors, load_all)

CONFIGS = [dict(order=(1, 0, 1), seasonal_order=(1, 1, 1, 7), trend="c"),
           dict(order=(1, 1, 1), seasonal_order=(1, 0, 1, 7), trend="c")]


def sarima_forecast(hist, train_end, horizon):
    """SARIMA forecast; returns (dict date->fc, config_used)."""
    h = hist[hist.index <= train_end]
    for i, cfg in enumerate(CONFIGS):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = SARIMAX(np.maximum(h.to_numpy(), 0.0), **cfg,
                              enforce_stationarity=False,
                              enforce_invertibility=False).fit(
                    disp=False, maxiter=200)
            conv = bool(getattr(fit, "mle_retvals", {}).get("converged", True))
            if not conv:
                continue
            pred = np.asarray(fit.get_forecast(steps=len(horizon)).predicted_mean)
            pred = np.maximum(pred, 0.0)
            return dict(zip(horizon, pred)), f"A" if i == 0 else "B"
        except Exception:
            continue
    lvl = float(h.iloc[-28:].mean())
    return {d: max(0.0, lvl) for d in horizon}, "C-flat28"


def aggregate(eval_df):
    """Category aggregation, identical to run_pipeline.py's feature2 block."""
    rows = []
    for cat, g in eval_df.groupby("therapeutic_category"):
        n_days = g["test_days"].sum()
        n_pos = n_days - g["zero_actual_days_excluded_from_mape"].sum()
        abs_err = (g["MAE_units"] * g["test_days"]).sum()
        pct_err = (g["MAPE_pct"] / 100 * (g["test_days"] - g["zero_actual_days_excluded_from_mape"])).sum()
        rows.append({"therapeutic_category": cat, "n_combos": len(g),
                     "pooled_MAE_units_per_day": round(abs_err / n_days, 2),
                     "pooled_MAPE_pct": round(pct_err / n_pos * 100, 1),
                     "mean_of_combo_MAPEs_pct": round(g["MAPE_pct"].mean(), 1),
                     "worst_combo_MAPE_pct": round(g["MAPE_pct"].max(), 1),
                     "worst_combo": g.loc[g["MAPE_pct"].idxmax(), "location_id"] + "/" +
                                    g.loc[g["MAPE_pct"].idxmax(), "medicine_id"],
                     "test_units_total": int(g["actual_units_test_window"].sum())})
    abs_all = (eval_df["MAE_units"] * eval_df["test_days"]).sum()
    pct_all = (eval_df["MAPE_pct"] / 100 *
               (eval_df["test_days"] - eval_df["zero_actual_days_excluded_from_mape"])).sum()
    n_all = eval_df["test_days"].sum()
    npos_all = n_all - eval_df["zero_actual_days_excluded_from_mape"].sum()
    rows.append({"therapeutic_category": "ALL CATEGORIES", "n_combos": len(eval_df),
                 "pooled_MAE_units_per_day": round(abs_all / n_all, 2),
                 "pooled_MAPE_pct": round(pct_all / npos_all * 100, 1),
                 "mean_of_combo_MAPEs_pct": round(eval_df["MAPE_pct"].mean(), 1),
                 "worst_combo_MAPE_pct": round(eval_df["MAPE_pct"].max(), 1),
                 "worst_combo": eval_df.loc[eval_df["MAPE_pct"].idxmax(), "location_id"] + "/" +
                                eval_df.loc[eval_df["MAPE_pct"].idxmax(), "medicine_id"],
                 "test_units_total": int(eval_df["actual_units_test_window"].sum())})
    return pd.DataFrame(rows)


def main():
    inv, bs, dd, pack = load_all()
    first_dates = combo_first_dates(inv)
    names = combo_names(bs)
    horizon_eval = pd.date_range(EVAL_START, ASOF, freq="D")
    rows = []
    t0 = time.time()
    for i, key in enumerate(first_dates.index):
        loc, med = key
        s = combo_series(dd, loc, med, first_dates.loc[key], ASOF)
        if (TRAIN_END_EVAL - s.index[0]).days + 1 < MIN_FORECAST_HISTORY:
            continue
        fc, cfg = sarima_forecast(s, TRAIN_END_EVAL, horizon_eval)
        actual = s.loc[EVAL_START:ASOF].to_numpy()
        pred = np.array([fc[d] for d in horizon_eval])
        mae, mape, nzero = eval_errors(actual, pred)
        base = np.repeat(float(s.loc[:TRAIN_END_EVAL].iloc[-28:].mean()), len(actual))
        bmae, bmape, _ = eval_errors(actual, base)
        rows.append({
            "location_id": loc, "medicine_id": med,
            "medicine_name": names.loc[key, "medicine_name"],
            "therapeutic_category": names.loc[key, "therapeutic_category"],
            "sarima_config": cfg,
            "history_days_at_train_cutoff": (TRAIN_END_EVAL - s.index[0]).days + 1,
            "test_days": len(actual),
            "zero_actual_days_excluded_from_mape": nzero,
            "MAE_units": round(mae, 2), "MAPE_pct": round(mape, 1),
            "baseline_flat28_MAE": round(bmae, 2),
            "baseline_flat28_MAPE_pct": round(bmape, 1),
            "actual_units_test_window": int(actual.sum()),
            "forecast_units_test_window": round(float(pred.sum()), 1)})
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(first_dates)} combos fit "
                  f"({time.time()-t0:.0f}s elapsed)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/sarima_forecast_evaluation_by_combo.csv", index=False)
    cat = aggregate(df)
    cat.to_csv(f"{OUT_DIR}/sarima_forecast_evaluation_by_category.csv", index=False)
    print(f"\nconfigs used: {df['sarima_config'].value_counts().to_dict()}")
    print("\n=== SARIMA + 5yr, per category (same eval as orig method) ===")
    print(cat[["therapeutic_category", "n_combos", "pooled_MAE_units_per_day",
               "pooled_MAPE_pct", "mean_of_combo_MAPEs_pct"]].to_string(index=False))
    print(f"\ntotal fit time {time.time()-t0:.0f}s; wrote "
          f"sarima_forecast_evaluation_by_combo.csv + _by_category.csv")


if __name__ == "__main__":
    main()
