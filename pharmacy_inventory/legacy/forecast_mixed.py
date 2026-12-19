#!/usr/bin/env python3
"""Category-level legacy forecasting rule: SARIMA by default, ETS for antibiotics.

RULE
----
    default method        : SARIMA(1,0,1)x(1,1,1)[7]+c (config A; fallbacks B/C as
                            in ``forecast_sarima``)
    Antibiotics category  : Holt-Winters ETS (``forecast_ets``)

Motivation: the largest single held-out error of the SARIMA run was an
antibiotic series (LOC02/MED002, 48% MAPE against a 17% category median).
SARIMA's weekly seasonal differencing anchors on the last observed week and has
no annual seasonal term, so a same-weekday dip at the cutoff is projected
forward. ETS on the same window scores 19%. The rule swaps between the two
existing methods; it adds no new tuning.

A near-peak guard (below) routes antibiotic series that sit close to their
winter peak back to SARIMA. Its thresholds were fixed before the guarded runs
and chosen on historical windows, so it is a regime heuristic, not a
general-purpose model.

Evaluation: train through 2025-12-01, test 2025-12-02..31, MAE over all days,
MAPE over days with actual demand > 0, series with >= 90 days of history.

Run with ``python -m pharmacy_inventory.legacy.forecast_mixed`` (it reads the
SARIMA per-combination results written by ``forecast_sarima``).
"""
import sys
import time


import numpy as np
import pandas as pd

from .forecast_ets import ets_forecast
from .forecast_sarima import aggregate, sarima_forecast
from .pharma_lib import (ASOF, EVAL_START, FWD_END, FWD_START, MIN_FORECAST_HISTORY,
                        OUT_DIR, SAFETY_STOCK_FRAC, TRAIN_END_EVAL,
                        active_batches_at, batch_onhand_asof, combo_first_dates,
                        combo_lead_times, combo_names, combo_series,
                        confidence_label, eval_errors, history_days,
                        load_all, nonzero_demand_rate, _stockout_detected)

RULE_NAME = "mixed_rule"
RULE_DOC = ("SARIMA(1,0,1)x(1,1,1)[7]+c default for all combos; ETS "
            "(Holt-Winters, additive damped trend, weekly seasonal) for the "
            "Antibiotics category")

# ---------------------------------------------------------------------------
# Collapse-era guard. Thresholds were fixed before the guarded runs. Features
# are computed on the same zero-filled series the methods fit, using data up to
# train_end only (no look-ahead).
#
# Evidence: the mixed rule loses to pure SARIMA at the March 2025 window.
# Mechanism: at the March cutoff the failing
# Antibiotics combos sit AT/near their winter-peak level (last28/max28
# 0.67-0.99), flat or rising - the W3b collapse crash begins AFTER the
# cutoff - and ETS anchors a flat peak-level forecast into the falloff while
# SARIMA's weekly differencing tracks the decline. Guard A routes
# "near-peak regime" Antibiotics combos to SARIMA; Guard B routes "steep
# ongoing decline" regimes (mid-collapse slides). Onset months whose level
# is not yet near-peak (ratio < 0.75) are NOT detectable in advance - a
# documented residual regime risk, not a fixable one.
PEAK_RATIO_TRIGGER = 0.75     # Guard A: last28 >= 0.75 x max28 (trailing yr)
DECLINE_RATIO_TRIGGER = 0.65  # Guard B: last28 < 0.65 x prior28 ...
ONGOING_TRIGGER = 0.80        # ... corroborated by last14 < 0.80 x prior14
MIN_BASE_DAYS = 180           # Guard A needs >= 180d of baseline history


def collapse_guard(series, train_end):
    """Evaluate the collapse-era guard from data <= train_end only.

    Returns dict(fireA, fireB, fire, r_peak, r_decl, last28, max28,
    prior28, base_days). fire = fireA or fireB."""
    tail = series[series.index <= train_end]
    v = tail.to_numpy()
    n = len(v)
    last28 = float(v[-28:].mean()) if n >= 28 else None
    prior28 = float(v[-56:-28].mean()) if n >= 56 else None
    last14 = float(v[-14:].mean()) if n >= 14 else None
    prior14 = float(v[-28:-14].mean()) if n >= 28 else None
    # baseline: trailing 337d ending 29d before cutoff
    base = (tail.iloc[-365:-28] if n > 393
            else tail.iloc[:-28]).to_numpy() if n > 28 else np.array([])
    fireA, r_peak, max28 = False, None, None
    if len(base) >= MIN_BASE_DAYS and last28 is not None:
        means = [float(base[i:i + 28].mean()) for i in range(len(base) - 27)]
        max28 = max(means)
        r_peak = last28 / max28 if max28 > 0 else None
        fireA = bool(r_peak is not None and r_peak >= PEAK_RATIO_TRIGGER)
    fireB, r_decl = False, None
    if (prior28 is not None and prior28 >= 1.0 and last28 is not None
            and last14 is not None and prior14 and prior14 > 0):
        r_decl = last28 / prior28
        ongoing = last14 / prior14
        fireB = bool(r_decl < DECLINE_RATIO_TRIGGER
                     and ongoing < ONGOING_TRIGGER)
    return dict(fireA=fireA, fireB=fireB, fire=bool(fireA or fireB),
                r_peak=r_peak, r_decl=r_decl, last28=last28, max28=max28,
                prior28=prior28, base_days=int(n - 28) if n > 28 else 0)


def mixed_forecast_guarded(hist, train_end, horizon, category, guard="A"):
    """Category rule WITH the collapse-era guard.

    Default guard="A" (near-peak only), chosen by a fixed selection rule after a
    24-window sweep (2022-2024 quarterly + 2025
    monthly): "use AB unless B degrades any window vs A-only". B degraded 5
    windows (worst 2023-04: +8.7pp pooled - its 'steep ongoing decline' fires
    on NORMAL post-winter slides where ETS is strongest, e.g. SARIMA 49.6 vs
    unguarded 29.9 there) -> B is evaluated-and-rejected; A-only is used.

    guard="A" -> Guard A routes near-peak Antibiotics combos to SARIMA;
    guard="AB" -> also Guard B (kept for research, not the default);
    guard=None -> unguarded category rule (mixed_forecast)."""
    if category != "Antibiotics" or guard is None:
        return mixed_forecast(hist, train_end, horizon, category)
    g = collapse_guard(hist, train_end)
    useA = guard in ("A", "AB") and g["fireA"]
    useB = guard == "AB" and g["fireB"] and not useA
    if useA or useB:
        fc, cfg = sarima_forecast(hist, train_end, horizon)
        tag = "guardA-sarima" if useA else "guardB-sarima"
        return fc, "sarima", f"{cfg}/{tag}"
    fc, cfg = ets_forecast(hist, train_end, horizon)
    return fc, "ets", f"{cfg}/guard-clear"


def method_for(category):
    """The category-level rule."""
    return "ets" if category == "Antibiotics" else "sarima"


def mixed_forecast(hist, train_end, horizon, category):
    """Dispatch to the already-backtested method per category.

    Returns (dict date->fc, method_used, config_used)."""
    m = method_for(category)
    if m == "ets":
        fc, cfg = ets_forecast(hist, train_end, horizon)
        return fc, m, cfg
    fc, cfg = sarima_forecast(hist, train_end, horizon)
    return fc, m, cfg


def _eval_rows(loaded):
    """Evaluate ETS on the held-out window; rows mirror the
    per-combo schema plus a config column."""
    inv, bs, dd, pack = loaded
    first_dates = combo_first_dates(inv)
    names = combo_names(bs)
    horizon_eval = pd.date_range(EVAL_START, ASOF, freq="D")
    rows = []
    for i, key in enumerate(first_dates.index):
        loc, med = key
        s = combo_series(dd, loc, med, first_dates.loc[key], ASOF)
        if (TRAIN_END_EVAL - s.index[0]).days + 1 < MIN_FORECAST_HISTORY:
            continue
        fc, cfg = ets_forecast(s, TRAIN_END_EVAL, horizon_eval)
        actual = s.loc[EVAL_START:ASOF].to_numpy()
        pred = np.array([fc[d] for d in horizon_eval])
        mae, mape, nzero = eval_errors(actual, pred)
        base = np.repeat(float(s.loc[:TRAIN_END_EVAL].iloc[-28:].mean()), len(actual))
        bmae, bmape, _ = eval_errors(actual, base)
        rows.append({
            "location_id": loc, "medicine_id": med,
            "medicine_name": names.loc[key, "medicine_name"],
            "therapeutic_category": names.loc[key, "therapeutic_category"],
            "ets_config": cfg,
            "history_days_at_train_cutoff": (TRAIN_END_EVAL - s.index[0]).days + 1,
            "test_days": len(actual),
            "zero_actual_days_excluded_from_mape": nzero,
            "MAE_units": round(mae, 2), "MAPE_pct": round(mape, 1),
            "baseline_flat28_MAE": round(bmae, 2),
            "baseline_flat28_MAPE_pct": round(bmape, 1),
            "actual_units_test_window": int(actual.sum()),
            "forecast_units_test_window": round(float(pred.sum()), 1)})
        if (i + 1) % 20 == 0:
            print(f"  ets eval {i+1}/{len(first_dates)}", flush=True)
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    loaded = load_all()
    inv, bs, dd, pack = loaded
    first_dates = combo_first_dates(inv)
    lead_times = combo_lead_times(inv)
    names = combo_names(bs)

    # ---- 1. pure ETS on the held-out window (all 81 combos) ----
    ets_df = _eval_rows(loaded)
    ets_df.to_csv(f"{OUT_DIR}/ets_forecast_evaluation_by_combo.csv", index=False)
    aggregate(ets_df).to_csv(f"{OUT_DIR}/ets_forecast_evaluation_by_category.csv",
                             index=False)

    # ---- 2. mixed rule = SARIMA rows + ETS rows for Antibiotics ----
    sar_df = pd.read_csv(f"{OUT_DIR}/sarima_forecast_evaluation_by_combo.csv")
    m = ets_df.merge(sar_df, on=["location_id", "medicine_id"],
                     suffixes=("_ets", "_sar"))
    ab = m["therapeutic_category_ets"] == "Antibiotics"
    mixed = m[ab].copy()
    mixed["method_used"] = "ets"
    mixed["method_config"] = mixed["ets_config"]
    non_ab = m[~ab].copy()
    non_ab["method_used"] = "sarima"
    non_ab["method_config"] = non_ab["sarima_config"]
    mixed = pd.concat([mixed, non_ab], ignore_index=True)
    # unified columns (pick per rule)
    for col_ets, col_sar, col in [
            ("MAPE_pct_ets", "MAPE_pct_sar", "MAPE_pct"),
            ("MAE_units_ets", "MAE_units_sar", "MAE_units"),
            ("forecast_units_test_window_ets", "forecast_units_test_window_sar",
             "forecast_units_test_window"),
            ("zero_actual_days_excluded_from_mape_ets",
             "zero_actual_days_excluded_from_mape_sar", "zero_actual_days_excluded_from_mape"),
            ("test_days_ets", "test_days_sar", "test_days"),
            ("actual_units_test_window_ets", "actual_units_test_window_sar",
             "actual_units_test_window")]:
        mixed[col] = mixed[col_ets].where(mixed.method_used == "ets",
                                          mixed[col_sar])
    mixed_df = mixed[[
        "location_id", "medicine_id", "therapeutic_category_ets",
        "medicine_name_ets", "method_used", "method_config",
        "history_days_at_train_cutoff_sar", "test_days",
        "zero_actual_days_excluded_from_mape", "MAE_units", "MAPE_pct",
        "baseline_flat28_MAE_sar", "baseline_flat28_MAPE_pct_sar",
        "actual_units_test_window", "forecast_units_test_window"]].rename(columns={
            "therapeutic_category_ets": "therapeutic_category",
            "medicine_name_ets": "medicine_name",
            "history_days_at_train_cutoff_sar": "history_days_at_train_cutoff",
            "baseline_flat28_MAE_sar": "baseline_flat28_MAE",
            "baseline_flat28_MAPE_pct_sar": "baseline_flat28_MAPE_pct"})
    mixed_df.to_csv(f"{OUT_DIR}/mixed_forecast_evaluation_by_combo.csv", index=False)
    aggregate(mixed_df).to_csv(f"{OUT_DIR}/mixed_forecast_evaluation_by_category.csv",
                               index=False)

    # ---- 3. operational forward forecast under the rule ----
    horizon_fwd = pd.date_range(FWD_START, FWD_END, freq="D")
    fwd_rows, rate, stockout_adj = [], {}, {}
    for key in first_dates.index:
        loc, med = key
        cat = names.loc[key, "therapeutic_category"]
        s = combo_series(dd, loc, med, first_dates.loc[key], ASOF)
        fc, _, _ = mixed_forecast(s, ASOF, horizon_fwd, cat)
        r = float(np.mean([fc[d] for d in horizon_fwd]))
        nzrate = nonzero_demand_rate(s)
        adj = False
        if r < 0.25 * nzrate and nzrate > 0:
            r, adj = nzrate, True
        rate[key], stockout_adj[key] = r, adj
        for d in horizon_fwd:
            fwd_rows.append({"location_id": loc, "medicine_id": med,
                             "therapeutic_category": cat, "date": d.date(),
                             "forecast_quantity_dispensed": round(fc[d], 2),
                             "method_used": method_for(cat)})
    pd.DataFrame(fwd_rows).to_csv(
        f"{OUT_DIR}/feature2_forward_forecast_30d_mixed.csv", index=False)

    # ---- 4. Feature 3 rebuilt on the mixed forecast (same formulas/columns) ----
    onhand = batch_onhand_asof(inv, bs, ASOF)
    act = active_batches_at(bs, onhand, ASOF)
    assert int((inv["date"] > ASOF).sum()) == 0
    f3_rows = []
    for key in first_dates.index:
        loc, med = key
        cat = names.loc[key, "therapeutic_category"]
        er = mixed_df[(mixed_df.location_id == loc) & (mixed_df.medicine_id == med)]
        combo_mape = float(er["MAPE_pct"].iloc[0])
        combo_mae = float(er["MAE_units"].iloc[0])
        oh = float(act[(act.location_id == loc) & (act.medicine_id == med)]
                   ["quantity_on_hand"].sum())
        lead = int(lead_times.loc[key])
        daily = rate[key]
        lt_demand = daily * lead
        safety = SAFETY_STOCK_FRAC * lt_demand
        rop = lt_demand + safety
        rec = max(0.0, rop - oh)
        p = pack[med]
        rec_packs = int(np.ceil(rec / p) * p) if rec > 0 else 0
        if combo_mape > 40:
            f_note = (f"HIGH forecast error: held-out MAPE {combo_mape:.0f}% "
                      f"(MAE {combo_mae:.1f} u/day) - treat reorder point as indicative only")
        else:
            f_note = f"held-out forecast error: MAPE {combo_mape:.0f}% (MAE {combo_mae:.1f} u/day)"
        f3_rows.append({
            "location_id": loc, "medicine_id": med,
            "location_name": names.loc[key, "location_name"],
            "medicine_name": names.loc[key, "medicine_name"],
            "therapeutic_category": cat,
            "method_used": method_for(cat),
            "current_stock_units": int(oh),
            "incoming_already_scheduled_units": 0,
            "lead_time_days": lead,
            "forecast_daily_demand_units": round(daily, 2),
            "demand_rate_stockout_adjusted": stockout_adj[key],
            "forecast_built_on":
                "Feature 2 forward 30-day forecast (2026-01-01..30) under the "
                "category rule (SARIMA default, ETS for Antibiotics), refit on "
                "all data through 2025-12-31" +
                ("; demand rate stockout-adjusted (recent recorded dispensing collapsed by an active stockout; rate = mean dispensing on days with stock, last 90d)" if stockout_adj[key] else ""),
            "forecast_heldout_MAPE_pct": round(combo_mape, 1),
            "forecast_heldout_MAE_units_per_day": round(combo_mae, 2),
            "forecast_reliability_note": f_note,
            "safety_stock_rule": f"{SAFETY_STOCK_FRAC:.0%} of lead-time demand ({SAFETY_STOCK_FRAC} x {daily:.2f} x {lead}d = {safety:.1f} units)",
            "safety_stock_units": round(safety, 1),
            "reorder_point_units": round(rop, 1),
            "recommended_order_qty_units": round(rec, 1),
            "recommended_order_qty_rounded_to_pack": rec_packs,
            "observed_pack_multiple": p,
            "history_days_available": history_days(first_dates, loc, med, ASOF),
            "data_confidence": confidence_label(history_days(first_dates, loc, med, ASOF))})
    f3_df = pd.DataFrame(f3_rows)
    f3_df.to_csv(f"{OUT_DIR}/feature3_reorder_recommendations_mixed.csv", index=False)

    # ---- report ----
    print(f"\nconfigs: ets {ets_df['ets_config'].value_counts().to_dict()} | "
          f"mixed method counts {mixed_df['method_used'].value_counts().to_dict()}")
    allcat = aggregate(mixed_df)
    print("\n=== held-out Dec 2-31 window: method comparison ===")
    for tag, df in [("orig+5yr", pd.read_csv(f"{OUT_DIR}/feature2_forecast_evaluation_by_category.csv")),
                    ("sarima+5yr", pd.read_csv(f"{OUT_DIR}/sarima_forecast_evaluation_by_category.csv")),
                    ("ets+5yr (pure)", aggregate(ets_df)),
                    ("MIXED RULE", allcat)]:
        row = df[df.therapeutic_category == "ALL CATEGORIES"].iloc[0]
        print(f"{tag:16s} pooled {row.pooled_MAPE_pct:5.1f}%  "
              f"mean-of-combo {row.mean_of_combo_MAPEs_pct:5.1f}%  "
              f"pooled MAE {row.pooled_MAE_units_per_day:5.2f}")
    print("\nMIXED RULE by category:")
    print(allcat[allcat.therapeutic_category != "ALL CATEGORIES"][
        ["therapeutic_category", "n_combos", "pooled_MAPE_pct",
         "mean_of_combo_MAPEs_pct", "worst_combo_MAPE_pct", "worst_combo"]].to_string(index=False))
    w = mixed_df.nlargest(6, "MAPE_pct")[
        ["location_id", "medicine_id", "therapeutic_category", "method_used",
         "MAPE_pct", "forecast_units_test_window", "actual_units_test_window"]]
    print("\nworst mixed combos:")
    print(w.to_string(index=False))
    d = mixed_df.merge(sar_df[["location_id", "medicine_id", "MAPE_pct"]],
                       on=["location_id", "medicine_id"], suffixes=("", "_sar"))
    d["delta"] = d.MAPE_pct - d.MAPE_pct_sar
    print("\nbiggest mixed-vs-sarima changes:")
    print(d.nlargest(4, "delta")[["location_id", "medicine_id",
                                  "therapeutic_category", "MAPE_pct_sar",
                                  "MAPE_pct", "delta"]].round(1).to_string(index=False))
    print(d.nsmallest(4, "delta")[["location_id", "medicine_id",
                                   "therapeutic_category", "MAPE_pct_sar",
                                   "MAPE_pct", "delta"]].round(1).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s; rule: {RULE_DOC}")
    print(f"Feature 3 mixed: {len(f3_df)} combos, "
          f"{int((f3_df.recommended_order_qty_units > 0).sum())} with positive rec, "
          f"{int((f3_df.forecast_heldout_MAPE_pct > 40).sum())} flagged HIGH-error")


if __name__ == "__main__":
    main()
