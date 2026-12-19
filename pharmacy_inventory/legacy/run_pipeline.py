#!/usr/bin/env python3
"""LEGACY pharmacy pipeline, kept unchanged in logic for reproducible comparison.

Run with ``python -m pharmacy_inventory.legacy.run_pipeline``. Read-only on the
dataset; outputs go to outputs/legacy/ (override with PHARMA_OUT_DIR) as CSVs
plus a self_checks.json.

As-of date: 2025-12-31 (the dataset's final day = the data's "today").
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .pharma_lib import (ASOF, DATA_DIR, EVAL_START, FWD_END, FWD_START, LEVEL_WINDOW,
                        OUT_DIR,
                        LONG_WINDOW_NOTE_DAYS, MIN_FORECAST_HISTORY,
                        SAFETY_STOCK_FRAC, TRAIN_END_EVAL, WEEKDAY_WINDOW,
                        active_batches_at, alert_tier, batch_onhand_asof,
                        combo_first_dates, combo_lead_times, combo_names,
                        combo_series, confidence_label, eval_errors,
                        forecast_combo, history_days, load_all,
                        nonzero_demand_rate, _stockout_detected,
                        LOW_STOCK_DAYS, FILL_TARGET_DAYS)

OUT = Path(OUT_DIR)
OUT.mkdir(parents=True, exist_ok=True)
FILES = ["inventory_daily.csv", "batch_summary.csv", "demand_daily.csv"]

CHECKS = {}   # everything the report builder needs


def save(df, name):
    df.to_csv(OUT / name, index=False)
    print(f"  saved {name} ({len(df)} rows)")


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ===========================================================================
# 0. Load + provenance
# ===========================================================================
print("=== load dataset (read-only) ===")
inv, bs, dd, pack = load_all()
first_dates = combo_first_dates(inv)
lead_times = combo_lead_times(inv)
names = combo_names(bs)
CHECKS["sha256_before"] = {f: sha256_of(str(Path(DATA_DIR) / f)) for f in FILES}

CHECKS["dataset"] = dict(
    inv_rows=int(len(inv)), batches=int(len(bs)), combo_days=int(len(dd)),
    date_range=[str(inv["date"].min().date()), str(inv["date"].max().date())],
    asof=str(ASOF.date()))

# confidence per combo at the as-of date
hist_days = {}
conf = {}
for key in first_dates.index:
    hd = history_days(first_dates, key[0], key[1], ASOF)
    hist_days[key] = hd
    conf[key] = confidence_label(hd)
conf_df = pd.DataFrame(
    [{"location_id": k[0], "medicine_id": k[1],
      "location_name": names.loc[k, "location_name"],
      "medicine_name": names.loc[k, "medicine_name"],
      "therapeutic_category": names.loc[k, "therapeutic_category"],
      "first_recorded_date": first_dates.loc[k].date(),
      "history_days_available": hist_days[k],
      "data_confidence": conf[k]} for k in first_dates.index])
save(conf_df, "data_confidence_by_combo.csv")
CHECKS["confidence"] = dict(
    High=int((conf_df["data_confidence"] == "High confidence").sum()),
    Medium=int((conf_df["data_confidence"] == "Medium confidence").sum()),
    Low=int((conf_df["data_confidence"] == "Low confidence").sum()),
    medium_combos=[f"{r.location_id}/{r.medicine_id} ({r.medicine_name}, first "
                   f"{r.first_recorded_date}, {r.history_days_available}d)"
                   for r in conf_df[conf_df["data_confidence"] == "Medium confidence"].itertuples()],
    rule="High >=365d, Medium 90-364d, Low <90d; history_days_available = as_of - first_recorded_date")
print(f"confidence: High={CHECKS['confidence']['High']} "
      f"Medium={CHECKS['confidence']['Medium']} Low={CHECKS['confidence']['Low']}")

# ===========================================================================
# Feature 2 first (3, 5, 7 are deterministic GIVEN the forecast)
# ===========================================================================
print("\n=== Feature 2: demand forecasting ===")
method = ("weekday-profile x robust recent level x last-year seasonal lift "
          "(seasonal-naive family). Level = winsorized mean (p90) of the last "
          "28 weekday-deseasonalized days; when a stockout is detected (>=5 "
          "zero-stock days in the last 28; a missing combo-day means zero "
          "stock) the level uses the nonzero days of the last 90 instead "
          "(censored-demand handling). Weekday factors from full history, "
          "shrunk toward 1 for sparse days. Seasonal lift per forecast date = "
          "same-weekday 7-day window 364 days back / the 56 days before it, "
          "clamped [0.5, 2.0], smoothed over 7 days and shrunk toward 1.0 in "
          "proportion to the combo's measured seasonal strength; 1.0 when no "
          "full prior-year window exists")
CHECKS["f2_method"] = method
CHECKS["f2_threshold"] = MIN_FORECAST_HISTORY

horizon_eval = pd.date_range(EVAL_START, ASOF, freq="D")      # 30 held-out days
horizon_fwd = pd.date_range(FWD_START, FWD_END, freq="D")     # next 30 days

eval_rows, fwd_rows, rate, stockout_adj = [], [], {}, {}
excluded = []
for key in first_dates.index:
    loc, med = key
    s = combo_series(dd, loc, med, first_dates.loc[key], ASOF)
    # --- held-out evaluation: train <= 2025-12-01, test = 2025-12-02..31 ---
    fc, err = forecast_combo(s, TRAIN_END_EVAL, horizon_eval)
    if fc is None:
        excluded.append({"location_id": loc, "medicine_id": med, "reason": err})
        continue
    actual = s.loc[EVAL_START:ASOF].to_numpy()
    pred = np.array([fc[d] for d in horizon_eval])
    mae, mape, nzero = eval_errors(actual, pred)
    base = np.repeat(float(s.loc[:TRAIN_END_EVAL].iloc[-LEVEL_WINDOW:].mean()), len(actual))
    bmae, bmape, _ = eval_errors(actual, base)
    hd = (TRAIN_END_EVAL - first_dates.loc[key]).days + 1
    eval_rows.append({
        "stockout_in_28d_before_train_cutoff": _stockout_detected(s[s.index <= TRAIN_END_EVAL]),
        "location_id": loc, "medicine_id": med, "medicine_name": names.loc[key, "medicine_name"],
        "therapeutic_category": names.loc[key, "therapeutic_category"],
        "history_days_at_train_cutoff": hd, "test_days": len(actual),
        "zero_actual_days_excluded_from_mape": nzero,
        "MAE_units": round(mae, 2), "MAPE_pct": round(mape, 1),
        "baseline_flat28_MAE": round(bmae, 2), "baseline_flat28_MAPE_pct": round(bmape, 1),
        "actual_units_test_window": int(actual.sum()),
        "forecast_units_test_window": round(float(pred.sum()), 1),
        "data_confidence": conf[key]})
    # --- forward forecast: refit on ALL data through 2025-12-31 ---
    fcf, err2 = forecast_combo(s, ASOF, horizon_fwd)
    if fcf is None:
        excluded.append({"location_id": loc, "medicine_id": med, "reason": "fwd " + err2})
        continue
    for d in horizon_fwd:
        fwd_rows.append({"location_id": loc, "medicine_id": med,
                         "medicine_name": names.loc[key, "medicine_name"],
                         "therapeutic_category": names.loc[key, "therapeutic_category"],
                         "date": d.date(), "forecast_quantity_dispensed": round(fcf[d], 2),
                         "data_confidence": conf[key]})
        nzrate = nonzero_demand_rate(s)
    r = float(np.mean([fcf[d] for d in horizon_fwd]))
    stockout_adj[key] = False
    if r < 0.25 * nzrate and nzrate > 0:
        r = nzrate
        stockout_adj[key] = True
    rate[key] = r

eval_df = pd.DataFrame(eval_rows)
fwd_df = pd.DataFrame(fwd_rows)
save(eval_df, "feature2_forecast_evaluation_by_combo.csv")
save(fwd_df, "feature2_forward_forecast_30d.csv")

cat_rows = []
for cat, g in eval_df.groupby("therapeutic_category"):
    sub_eval = eval_df[eval_df["therapeutic_category"] == cat]
    # pooled errors: rebuild from per-combo sums
    n_days = g["test_days"].sum()
    n_pos = n_days - g["zero_actual_days_excluded_from_mape"].sum()
    abs_err = (g["MAE_units"] * g["test_days"]).sum()
    pct_err = (g["MAPE_pct"] / 100 * (g["test_days"] - g["zero_actual_days_excluded_from_mape"])).sum()
    b_abs = (g["baseline_flat28_MAE"] * g["test_days"]).sum()
    cat_rows.append({
        "therapeutic_category": cat, "n_combos": len(g),
        "pooled_MAE_units_per_day": round(abs_err / n_days, 2),
        "pooled_MAPE_pct": round(pct_err / n_pos * 100, 1),
        "baseline_flat28_pooled_MAE": round(b_abs / n_days, 2),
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
cat_rows.append({"therapeutic_category": "ALL CATEGORIES", "n_combos": len(eval_df),
                 "pooled_MAE_units_per_day": round(abs_all / n_all, 2),
                 "pooled_MAPE_pct": round(pct_all / npos_all * 100, 1),
                 "baseline_flat28_pooled_MAE": round((eval_df["baseline_flat28_MAE"] * eval_df["test_days"]).sum() / n_all, 2),
                 "mean_of_combo_MAPEs_pct": round(eval_df["MAPE_pct"].mean(), 1),
                 "worst_combo_MAPE_pct": round(eval_df["MAPE_pct"].max(), 1),
                 "worst_combo": eval_df.loc[eval_df["MAPE_pct"].idxmax(), "location_id"] + "/" +
                                eval_df.loc[eval_df["MAPE_pct"].idxmax(), "medicine_id"],
                 "test_units_total": int(eval_df["actual_units_test_window"].sum())})
cat_df = pd.DataFrame(cat_rows)
save(cat_df, "feature2_forecast_evaluation_by_category.csv")

CHECKS["f2"] = dict(
    method=method,
    test_window=[str(EVAL_START.date()), str(ASOF.date())],
    forward_window=[str(FWD_START.date()), str(FWD_END.date())],
    train_cutoff=str(TRAIN_END_EVAL.date()),
    threshold_days=MIN_FORECAST_HISTORY,
    n_forecasted=int(len(eval_df)), n_combos_total=int(len(first_dates)),
    n_excluded=len(excluded), excluded=excluded,
    mape_convention="MAPE over test days with actual > 0; zero-actual days "
                    "excluded and counted separately",
    zero_actual_days_total=int(eval_df["zero_actual_days_excluded_from_mape"].sum()),
    categories=cat_rows)
print(cat_df.to_string(index=False))

# ===========================================================================
# Feature 1: tiered expiry alerts
# ===========================================================================
print("\n=== Feature 1: tiered expiry alerts ===")
onhand_end = batch_onhand_asof(inv, bs, ASOF)
act = active_batches_at(bs, onhand_end, ASOF)
# consistency with the dataset's own status labels
assert (bs["status"] == "active_at_dataset_end").sum() == len(act), "active set mismatch"
assert set(act["batch_id"]) == set(bs.loc[bs["status"] == "active_at_dataset_end", "batch_id"])
print(f"active batches at {ASOF.date()}: {len(act)} (== batch_summary status, verified)")

act = act.sort_values(["location_id", "medicine_id", "expiry_date", "batch_id"])
act["days_to_expiry"] = (act["expiry_date"] - ASOF).dt.days
act["alert_tier"] = act["days_to_expiry"].map(alert_tier)
act["history_days_available"] = [hist_days[(r.location_id, r.medicine_id)] for r in act.itertuples()]
act["data_confidence"] = [conf[(r.location_id, r.medicine_id)] for r in act.itertuples()]
f1_cols = ["batch_id", "location_id", "location_name", "medicine_id", "medicine_name",
           "therapeutic_category", "quantity_on_hand", "unit_cost", "expiry_date",
           "days_to_expiry", "alert_tier", "history_days_available", "data_confidence"]
save(act[f1_cols], "feature1_tiered_expiry_alerts.csv")
tier_counts = act["alert_tier"].value_counts().to_dict()
print("tier counts:", tier_counts)
CHECKS["f1_counts"] = tier_counts
CHECKS["f1_critical_empty_note"] = (
    "By dataset construction a batch whose expiry_date <= as-of was already "
    "written off (status expired_unused, handled in Feature 6 as realized "
    "waste), so no ACTIVE batch can have days_to_expiry <= 0: the 0-day/"
    "Critical tier is legitimately empty at this as-of date. Closest to the "
    f"threshold: soonest active expiry {act['expiry_date'].min().date()} "
    f"({act['days_to_expiry'].min()} days out).")

# --- self-check: 5 random batches verified by hand ---
rng = np.random.default_rng(42)
sample = act.sample(5, random_state=42)
hand = []
for r in sample.itertuples():
    dte = (r.expiry_date - ASOF).days
    if dte <= 0:
        t = "0-day / Critical"
    elif dte <= 30:
        t = "30-day / Act Now"
    elif dte <= 60:
        t = "60-day / Watch"
    else:
        t = "Normal"
    ok = (t == r.alert_tier) and (dte == r.days_to_expiry)
    hand.append({"batch_id": r.batch_id, "expiry_date": str(r.expiry_date.date()),
                 "as_of": str(ASOF.date()),
                 "arithmetic": f"{r.expiry_date.date()} - {ASOF.date()} = {dte} days",
                 "tier_by_hand": t, "tier_by_engine": r.alert_tier, "match": bool(ok)})
    print(f"  hand-check {r.batch_id}: {r.expiry_date.date()} - {ASOF.date()} = {dte}d -> {t} "
          f"(engine: {r.alert_tier}) match={ok}")
CHECKS["f1_selfcheck"] = hand
assert all(h["match"] for h in hand)
# boundary unit test of the tier function itself
assert alert_tier(0) == "0-day / Critical" and alert_tier(-5) == "0-day / Critical"
assert alert_tier(30) == "30-day / Act Now" and alert_tier(31) == "60-day / Watch"
assert alert_tier(60) == "60-day / Watch" and alert_tier(61) == "Normal"
CHECKS["f1_boundaries"] = "tier(-5)=tier(0)=Critical; tier(30)=Act Now; tier(31)=tier(60)=Watch; tier(61)=Normal -- all asserted in code"

# ===========================================================================
# Feature 4: FEFO ranking
# ===========================================================================
print("\n=== Feature 4: FEFO ranking ===")
fefo_rows, fefo_examples = [], []
combos_multi = act.groupby(["location_id", "medicine_id"]).size()
multi_keys = sorted(combos_multi[combos_multi > 1].index.tolist())
single_keys = sorted(combos_multi[combos_multi == 1].index.tolist())
zero_keys = [k for k in first_dates.index if k not in combos_multi.index]

for key in multi_keys:
    g = act[(act["location_id"] == key[0]) & (act["medicine_id"] == key[1])]
    g = g.sort_values(["expiry_date", "batch_id"], kind="stable")
    ranked = g.reset_index(drop=True)
    # pure-sort proof: rank equals a sort on expiry_date alone (stable)
    pure = g.sort_values("expiry_date", kind="stable")
    assert (pure["batch_id"].tolist() == ranked["batch_id"].tolist()), f"FEFO not a pure expiry sort for {key}"
    assert ranked["expiry_date"].is_monotonic_increasing
    for i, r in enumerate(ranked.itertuples(), start=1):
        fefo_rows.append({
            "location_id": key[0], "medicine_id": key[1],
            "medicine_name": r.medicine_name, "therapeutic_category": r.therapeutic_category,
            "location_name": r.location_name,
            "fefo_rank": i, "batch_id": r.batch_id, "expiry_date": r.expiry_date.date(),
            "quantity_on_hand": int(r.quantity_on_hand),
            "arrival_date": r.arrival_date.date(),
            "instruction": ("Dispense this batch first" if i == 1 else
                            f"Dispense after rank {i-1} ({ranked.iloc[i-2]['batch_id']})"),
            "history_days_available": hist_days[key], "data_confidence": conf[key]})
    if len(ranked) >= 2:
        fefo_examples.append({
            "location_id": key[0], "medicine_id": key[1],
            "medicine_name": ranked.iloc[0]["medicine_name"],
            "batches": [{"rank": i + 1, "batch_id": b["batch_id"],
                         "expiry_date": str(b["expiry_date"].date()),
                         "arrival_date": str(b["arrival_date"].date()),
                         "quantity_on_hand": int(b["quantity_on_hand"])}
                        for i, (_, b) in enumerate(ranked.iterrows())],
            "adjacent_pair_orderings_ok": bool(all(
                ranked["expiry_date"].iloc[i] <= ranked["expiry_date"].iloc[i + 1]
                for i in range(len(ranked) - 1)))})

fefo_df = pd.DataFrame(fefo_rows)
save(fefo_df, "feature4_fefo_ranking.csv")
print(f"combos ranked: {len(multi_keys)} | single-active-batch combos excluded: {len(single_keys)} "
      f"| zero-active-batch combos: {len(zero_keys)} ({zero_keys})")
# expiry ties?
ties = fefo_df.groupby(["location_id", "medicine_id", "expiry_date"]).size()
n_ties = int((ties > 1).sum())
print(f"expiry-date ties within a combo: {n_ties} (tie-break = batch_id = arrival order)")
# pick 3 proof examples, preferring ones where arrival order != expiry order
diff_order = [e for e in fefo_examples
              if [b["batch_id"] for b in e["batches"]] !=
                 sorted(e["batches"], key=lambda b: b["arrival_date"]) and False]
# find combos where sorting by arrival would give a DIFFERENT order than by expiry
diff_examples = []
for e in fefo_examples:
    by_arrival = [b["batch_id"] for b in sorted(e["batches"], key=lambda b: b["arrival_date"])]
    by_expiry = [b["batch_id"] for b in e["batches"]]
    if by_arrival != by_expiry:
        e["order_by_arrival_would_be"] = by_arrival
        diff_examples.append(e)
proof = (diff_examples[:2] + fefo_examples[:3])[:3]
CHECKS["f4"] = dict(
    n_combos_ranked=len(multi_keys), n_single_batch_excluded=len(single_keys),
    n_zero_batch_combos=len(zero_keys), zero_batch_combos=[f"{k[0]}/{k[1]}" for k in zero_keys],
    expiry_ties=n_ties,
    tie_break="batch_id ascending; batch ids are assigned in arrival order per combo, "
              "so (expiry, batch_id) equals the generator's own (expiry, arrival, batch_id) FEFO",
    proof_examples=proof,
    global_check="for every ranked combo: output order == stable sort on expiry_date alone "
                 "(asserted) and expiry dates non-decreasing (asserted)")
for e in proof:
    print(f"  proof {e['location_id']}/{e['medicine_id']}: " +
          " -> ".join(f"{b['batch_id']}(exp {b['expiry_date']}, arr {b['arrival_date']})" for b in e["batches"]))

# ===========================================================================
# Feature 3: reorder recommendations (deterministic given the forecast)
# ===========================================================================
print("\n=== Feature 3: reorder recommendations ===")
# incoming receipts already scheduled after the as-of date:
n_future_receipts = int((inv["date"] > ASOF).sum())
# by generator construction orders arriving after the dataset end are not
# recorded, so scheduled incoming is 0; verify from the ledger:
assert n_future_receipts == 0
f3_rows = []
for key in first_dates.index:
    loc, med = key
    mape_row = eval_df[(eval_df["location_id"] == loc) & (eval_df["medicine_id"] == med)]
    combo_mape = float(mape_row["MAPE_pct"].iloc[0])
    combo_mae = float(mape_row["MAE_units"].iloc[0])
    on_hand_combo = float(act[(act["location_id"] == loc) & (act["medicine_id"] == med)]["quantity_on_hand"].sum())
    lead = int(lead_times.loc[key])
    daily = rate[key]
    lt_demand = daily * lead
    safety = SAFETY_STOCK_FRAC * lt_demand
    rop = lt_demand + safety
    rec = max(0.0, rop - on_hand_combo)
    p = pack[med]
    rec_packs = int(np.ceil(rec / p) * p) if rec > 0 else 0
    if combo_mape > 40:
        f_note = (f"HIGH forecast error: held-out MAPE {combo_mape:.0f}% (MAE {combo_mae:.1f} u/day) "
                  f"- treat reorder point as indicative only")
    else:
        f_note = f"held-out forecast error: MAPE {combo_mape:.0f}% (MAE {combo_mae:.1f} u/day)"
    f3_rows.append({
        "location_id": loc, "medicine_id": med, "location_name": names.loc[key, "location_name"],
        "medicine_name": names.loc[key, "medicine_name"],
        "therapeutic_category": names.loc[key, "therapeutic_category"],
        "current_stock_units": int(on_hand_combo),
        "incoming_already_scheduled_units": 0,
        "lead_time_days": lead,
        "forecast_daily_demand_units": round(daily, 2),
        "demand_rate_stockout_adjusted": stockout_adj[key],
        "forecast_built_on": "Feature 2 forward 30-day forecast (2026-01-01..30), model refit on all data through 2025-12-31" +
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
        "history_days_available": hist_days[key], "data_confidence": conf[key]})
f3_df = pd.DataFrame(f3_rows)
save(f3_df, "feature3_reorder_recommendations.csv")
n_rec = int((f3_df["recommended_order_qty_units"] > 0).sum())
print(f"combos: {len(f3_df)} | with a positive recommended order: {n_rec}")
CHECKS["f3"] = dict(
    rule=f"reorder_point = forecast_daily_demand x lead_time_days + safety_stock, "
         f"safety_stock = {SAFETY_STOCK_FRAC:.0%} of lead-time demand (stated rule, "
         f"covers Poisson demand noise + minor forecast error; forecast MAPE is "
         f"reported next to every recommendation instead of being silently padded)",
    formula="recommended_order_qty = max(0, reorder_point - current_stock - incoming_scheduled)",
    incoming_note="incoming_already_scheduled = 0 for every combo: the ledger contains "
                  f"{n_future_receipts} receipt rows dated after the as-of date (verified) "
                  "because the generator does not record orders that would arrive after "
                  "the dataset window",
    n_combos=len(f3_df), n_positive=n_rec,
    n_high_mape_flagged=int((f3_df["forecast_heldout_MAPE_pct"] > 40).sum()),
    pack_rounding="recommended qty rounded up to the medicine's observed ordering "
                  "multiple (GCD of its receipt quantities, matches generator pack sizes)")

# ===========================================================================
# Feature 5: overstock detection (deterministic given the forecast)
# ===========================================================================
print("\n=== Features 5 & 7: per-date combo state ===")

def combo_states_at(asof, meds=None):
    """Per-combo operational state at end of `asof`: stock (reconstructed
    from the batch ledger), active-batch expiry window, near-expiry qty,
    forecast daily demand (train <= asof), days of stock (forecast-based and
    the validator's prior-14-day convention), confidence."""
    onh = batch_onhand_asof(inv, bs, asof)
    actdf = active_batches_at(bs, onh, asof)
    actdf = actdf.copy()
    actdf["dte"] = (actdf["expiry_date"] - asof).dt.days
    actdf["tier"] = actdf["dte"].map(alert_tier)
    if meds is not None:
        actdf = actdf[actdf["medicine_id"].isin(meds)]
    states = {}
    keys = [k for k in first_dates.index
            if (meds is None or k[1] in meds) and first_dates.loc[k] <= asof]
    for key in keys:
        loc, med = key
        b = actdf[(actdf["location_id"] == loc) & (actdf["medicine_id"] == med)]
        on_hand = float(b["quantity_on_hand"].sum())
        near = b[b["tier"].isin(["30-day / Act Now", "60-day / Watch"])]
        hor = pd.date_range(asof + pd.Timedelta(days=1), asof + pd.Timedelta(days=30), freq="D")
        s = combo_series(dd, loc, med, first_dates.loc[key], ASOF)
        fc, err = forecast_combo(s, asof, hor)
        fallback = False
        adjusted = False
        if fc is None:
            sub = dd[(dd["location_id"] == loc) & (dd["medicine_id"] == med) &
                     (dd["date"] < asof)].sort_values("date").tail(14)
            r = max(0.5, float(sub["quantity_dispensed"].mean())) if len(sub) else 0.0
            fallback = True
        else:
            r = float(np.mean([fc[d] for d in hor]))
            nzrate = nonzero_demand_rate(s)
            if r < 0.25 * nzrate and nzrate > 0:
                r = nzrate
                adjusted = True
        window_days = int((b["expiry_date"].min() - asof).days) if len(b) else None
        demand_through = r * window_days if window_days is not None else None
        flagged = bool(on_hand > demand_through) if window_days is not None else False
        excess = max(0.0, on_hand - demand_through) if window_days is not None else 0.0
        near_qty = float(near["quantity_on_hand"].sum())
        near_date = near["expiry_date"].min() if len(near) else None
        hd = int((asof - first_dates.loc[key]).days)
        dos_f = on_hand / r if r > 0 else float("inf")
        sub14 = dd[(dd["location_id"] == loc) & (dd["medicine_id"] == med) &
                   (dd["date"] < asof)].sort_values("date").tail(14)
        mean14 = max(0.5, float(sub14["quantity_dispensed"].mean())) if len(sub14) else 0.5
        cur = dd[(dd["location_id"] == loc) & (dd["medicine_id"] == med) & (dd["date"] == asof)]
        dd_onhand = float(cur["quantity_on_hand"].iloc[0]) if len(cur) else 0.0
        dos14 = dd_onhand / mean14 if len(cur) else 0.0
        states[key] = dict(on_hand=on_hand, n_batches=int(len(b)),
                           window_days=window_days,
                           soonest_expiry=b["expiry_date"].min() if len(b) else None,
                           demand_through=demand_through, flagged=flagged, excess=excess,
                           near_qty=near_qty, near_date=near_date, rate=r, fallback=fallback,
                           stockout_adjusted=adjusted,
                           dos_f=dos_f, dos14=dos14, dd_onhand=dd_onhand,
                           history_days=hd, confidence=confidence_label(hd))
    return states


states_all = combo_states_at(ASOF)
# cross-check: reconstructed combo stock vs demand_daily combo stock at as-of
mismatch = []
for key, st in states_all.items():
    if abs(st["on_hand"] - st["dd_onhand"]) > 1e-6:
        mismatch.append((key, st["on_hand"], st["dd_onhand"]))
CHECKS["stock_reconstruction_vs_demand_daily"] = dict(
    n_combos=len(states_all), n_mismatch=len(mismatch), mismatches=mismatch[:5])
print(f"combo stock reconstruction vs demand_daily at as-of: {len(states_all)-len(mismatch)}/{len(states_all)} agree exactly")

f5_rows, f5_excluded = [], []
for key in sorted(states_all):
    st = states_all[key]
    loc, med = key
    mape_row = eval_df[(eval_df["location_id"] == loc) & (eval_df["medicine_id"] == med)]
    combo_mape = float(mape_row["MAPE_pct"].iloc[0])
    if st["window_days"] is None:
        f5_excluded.append({"location_id": loc, "medicine_id": med,
                            "reason": "no active batch at as-of: no expiry wave to compare against"})
        continue
    note = ""
    if st["window_days"] > LONG_WINDOW_NOTE_DAYS:
        note = (f"long window ({st['window_days']}d): demand extrapolated at a flat "
                f"daily rate; seasonality beyond 30 days is not modeled")
    f5_rows.append({
        "location_id": loc, "medicine_id": med,
        "location_name": names.loc[key, "location_name"],
        "medicine_name": names.loc[key, "medicine_name"],
        "therapeutic_category": names.loc[key, "therapeutic_category"],
        "current_stock_units": int(st["on_hand"]),
        "incoming_already_scheduled_units": 0,
        "active_batches": st["n_batches"],
        "next_expiry_wave_date": st["soonest_expiry"].date(),
        "window_days_to_next_expiry_wave": st["window_days"],
        "forecast_daily_demand_units": round(st["rate"], 2),
        "forecast_basis": "Feature 2 forward forecast (2026-01-01..30) mean daily rate" +
                          (" (prior-14-day fallback)" if st["fallback"] else "") +
                          (" (stockout-adjusted demand rate)" if st["stockout_adjusted"] else ""),
        "forecast_heldout_MAPE_pct": round(combo_mape, 1),
        "demand_expected_through_window_units": round(st["demand_through"], 1),
        "overstocked": st["flagged"],
        "excess_units": round(st["excess"], 1),
        "comparison": (f"{int(st['on_hand'])} on hand + 0 incoming vs "
                       f"{st['demand_through']:.0f} expected over {st['window_days']}d "
                       f"(to {st['soonest_expiry'].date()})"),
        "note": note,
        "history_days_available": st["history_days"],
        "data_confidence": st["confidence"]})
f5_df = pd.DataFrame(f5_rows)
save(f5_df, "feature5_overstock_detection.csv")
n_flag = int(f5_df["overstocked"].sum())
print(f"combos evaluated: {len(f5_df)} | flagged overstocked: {n_flag} | excluded: {len(f5_excluded)} {f5_excluded}")
CHECKS["f5"] = dict(n_evaluated=len(f5_df), n_flagged=n_flag,
                    excluded=f5_excluded,
                    definition="overstocked = current_stock + incoming_scheduled (0, verified) > "
                               "forecast_daily_demand x days to the soonest active-batch expiry "
                               "(the next expiry wave); excess = stock - demand through window",
                    extrapolation_note="demand beyond the 30-day forecast window uses the same "
                                       "forecast mean daily rate (flat extrapolation, stated)",
                    long_window_notes=int((f5_df["window_days_to_next_expiry_wave"] > LONG_WINDOW_NOTE_DAYS).sum()))

# ===========================================================================
# Feature 6: waste-value rollup
# ===========================================================================
print("\n=== Feature 6: waste-value rollup ===")
realized = bs[bs["status"] == "expired_unused"].copy()
realized["value_usd_recomputed"] = (realized["expired_quantity"] * realized["unit_cost"]).round(2)
max_diff = float((realized["value_usd_recomputed"] - realized["expired_value_usd"]).abs().max())
print(f"realized waste: {len(realized)} batches; max |recomputed - dataset column| = ${max_diff:.4f}")
atrisk = act[act["alert_tier"].isin(["0-day / Critical", "30-day / Act Now"])].copy()
atrisk["value_usd"] = (atrisk["quantity_on_hand"] * atrisk["unit_cost"]).round(2)

def rollup(df, scope):
    rows = [{"scope": scope, "dimension": "total", "dimension_value": "ALL",
             "batches": int(len(df)),
             "units": int(df["units"].sum()),
             "value_usd": round(float(df["value_usd"].sum()), 2)}]
    for dim, col in [("location", "location_id"), ("therapeutic_category", "therapeutic_category")]:
        for k, g in df.groupby(col):
            rows.append({"scope": scope, "dimension": dim, "dimension_value": k,
                         "batches": int(len(g)), "units": int(g["units"].sum()),
                         "value_usd": round(float(g["value_usd"].sum()), 2)})
    return rows

realized_r = realized.rename(columns={"expired_quantity": "units", "value_usd_recomputed": "value_usd"})
atrisk_r = atrisk.rename(columns={"quantity_on_hand": "units", "value_usd": "value_usd"})
roll_rows = rollup(realized_r, "realized_waste (already expired_unused)") + \
            rollup(atrisk_r, "at_risk (0-day/Critical + 30-day/Act Now tiers)")
roll_df = pd.DataFrame(roll_rows)
save(roll_df, "feature6_waste_value_rollup.csv")

f6_detail = pd.concat([
    realized[["batch_id", "location_id", "location_name", "medicine_id", "medicine_name",
              "therapeutic_category", "expiry_date", "expired_quantity", "unit_cost",
              "value_usd_recomputed", "expired_value_usd", "scenario_tags"]]
        .rename(columns={"expired_quantity": "quantity", "value_usd_recomputed": "value_usd"})
        .assign(waste_class="realized (expired_unused)"),
    atrisk[["batch_id", "location_id", "location_name", "medicine_id", "medicine_name",
            "therapeutic_category", "expiry_date", "quantity_on_hand", "unit_cost",
            "value_usd", "alert_tier", "data_confidence"]]
        .rename(columns={"quantity_on_hand": "quantity"})
        .assign(waste_class="at-risk (" + atrisk["alert_tier"] + ")")],
    ignore_index=True)
save(f6_detail, "feature6_waste_value_by_batch.csv")

tot_real = float(realized["value_usd_recomputed"].sum())
tot_risk = float(atrisk["value_usd"].sum())
print(f"total realized waste value: ${tot_real:,.2f} | total at-risk value: ${tot_risk:,.2f} "
      f"({len(atrisk)} batches)")
CHECKS["f6"] = dict(
    realized_batches=int(len(realized)), realized_units=int(realized["expired_quantity"].sum()),
    realized_value=round(tot_real, 2),
    matches_validation_report=abs(tot_real - 196902.07) < 0.01,
    max_per_batch_diff_vs_column=round(max_diff, 4),
    atrisk_batches=int(len(atrisk)), atrisk_units=int(atrisk["quantity_on_hand"].sum()),
    atrisk_value=round(tot_risk, 2),
    atrisk_tier_counts=atrisk["alert_tier"].value_counts().to_dict(),
    rollup=roll_rows)
# --- self-check: hand recompute of 3 realized + 1 at-risk batch ---
sc6 = []
for r in realized.nlargest(3, "value_usd_recomputed").itertuples():
    v = round(r.expired_quantity * r.unit_cost, 2)
    ok = abs(v - r.value_usd_recomputed) < 0.005 and abs(v - r.expired_value_usd) < 0.005
    sc6.append({"batch_id": r.batch_id, "class": "realized",
                "arithmetic": f"{r.expired_quantity} units x ${r.unit_cost:.4f} = ${v:.2f}",
                "dataset_column_usd": float(r.expired_value_usd), "match": bool(ok)})
    print(f"  hand-check realized {r.batch_id}: {r.expired_quantity} x ${r.unit_cost:.4f} = ${v:.2f} "
          f"(dataset says ${r.expired_value_usd:.2f}) match={ok}")
if len(atrisk):
    r = atrisk.nlargest(1, "value_usd").iloc[0]
    v = round(r["quantity_on_hand"] * r["unit_cost"], 2)
    ok = abs(v - r["value_usd"]) < 0.005
    sc6.append({"batch_id": r["batch_id"], "class": f"at-risk ({r['alert_tier']})",
                "arithmetic": f"{int(r['quantity_on_hand'])} units x ${r['unit_cost']:.4f} = ${v:.2f}",
                "dataset_column_usd": None, "match": bool(ok)})
    print(f"  hand-check at-risk {r['batch_id']}: {int(r['quantity_on_hand'])} x ${r['unit_cost']:.4f} = ${v:.2f} match={ok}")
CHECKS["f6_selfcheck"] = sc6
assert all(x["match"] for x in sc6)

# ===========================================================================
# Feature 7: cross-location transfer suggestions
# ===========================================================================
print("\n=== Feature 7: cross-location transfer suggestions ===")
TRIGGER_IMBALANCE = ("severe cross-location imbalance (donor days-of-stock >= 3x receiver's "
                     "and donor >= 30d)")

def transfer_suggestions(states, asof):
    rows = []
    meds = sorted({k[1] for k in states})
    for med in meds:
        keys = [k for k in states if k[1] == med]
        for rkey in keys:
            rs = states[rkey]
            if rs["rate"] <= 0:
                continue
            if rs["dos_f"] >= LOW_STOCK_DAYS:   # 21 days: ~3 weeks of cover
                continue
            # a receiver counts as "running low" only if a usable donor exists:
            # a Feature-5 overstocked site, a site holding a 30/60-day-tier
            # batch (with >=21d own cover), or a site holding >= 3x its days of
            # stock (the dataset's own imbalance criterion) and >= 30d.
            donor_exists = False
            for dkey in keys:
                if dkey[0] == rkey[0]:
                    continue
                ds = states[dkey]
                if ds["rate"] <= 0:
                    continue
                if (ds["flagged"] and ds["excess"] > 0) or \
                   (ds["near_qty"] > 0 and ds["dos_f"] >= 21) or \
                   (ds["dos_f"] >= 30 and ds["dos_f"] >= 3.0 * max(rs["dos_f"], 0.2)):
                    donor_exists = True
                    break
            if not donor_exists:
                continue
            fill_days = FILL_TARGET_DAYS
            shortfall = max(0.0, fill_days * rs["rate"] - rs["on_hand"])
            if shortfall <= 0:
                continue
            for dkey in keys:
                if dkey[0] == rkey[0]:
                    continue
                ds = states[dkey]
                if ds["rate"] <= 0:
                    continue
                triggers, cands = [], []
                if ds["flagged"] and ds["excess"] > 0:
                    triggers.append("overstock flag (Feature 5)")
                    cands.append(ds["excess"])
                if ds["near_qty"] > 0 and ds["dos_f"] >= 21:
                    triggers.append("near-expiry batch (Feature 1, 30/60-day tier)")
                    cands.append(ds["near_qty"])
                if ds["dos_f"] >= 30 and ds["dos_f"] >= 3.0 * max(rs["dos_f"], 0.2):
                    triggers.append(TRIGGER_IMBALANCE)
                    cands.append(max(0.0, ds["on_hand"] - 30.0 * ds["rate"]))
                if not triggers:
                    continue
                available = max(cands)
                suggested = min(available, shortfall)
                if suggested <= 0:
                    continue
                p = pack[med]
                rows.append({
                    "as_of_date": asof.date(), "medicine_id": med,
                    "medicine_name": names.loc[dkey, "medicine_name"],
                    "therapeutic_category": names.loc[dkey, "therapeutic_category"],
                    "from_location_id": dkey[0], "from_location_name": names.loc[dkey, "location_name"],
                    "to_location_id": rkey[0], "to_location_name": names.loc[rkey, "location_name"],
                    "trigger": "; ".join(triggers),
                    "donor_stock_units": int(ds["on_hand"]),
                    "donor_days_of_stock_forecast": round(ds["dos_f"], 1),
                    "donor_available_units": round(available, 1),
                    "donor_available_breakdown": (f"overstock excess {ds['excess']:.0f}"
                                                  if ds["flagged"] and ds["excess"] > 0 else "") +
                                                 ("; near-expiry qty %.0f" % ds["near_qty"]
                                                  if ds["near_qty"] > 0 else ""),
                    "receiver_stock_units": int(rs["on_hand"]),
                    "receiver_days_of_stock_forecast": round(rs["dos_f"], 1),
                    "receiver_daily_demand_units": round(rs["rate"], 2),
                    "receiver_shortfall_units": round(shortfall, 1),
                    "shortfall_arithmetic": (f"fill to {fill_days:.0f}d x {rs['rate']:.2f}/d = "
                                             f"{fill_days * rs['rate']:.0f} - {int(rs['on_hand'])} "
                                             f"on hand = {shortfall:.0f}"),
                    "receiver_trigger_days_of_stock": LOW_STOCK_DAYS,
                    "receiver_fill_target_days": fill_days,
                    "suggested_transfer_units": int(round(suggested)),
                    "suggested_transfer_whole_packs": int(suggested // p) * p,
                    "pack_multiple": p,
                    "use_by_date": ds["near_date"].date() if ds["near_date"] is not None else None,
                    "use_by_note": (f"receiver must consume before {ds['near_date'].date()} "
                                    f"(donor's nearest 30/60-day-tier batch expiry)"
                                    ) if ds["near_date"] is not None else "",
                    "receiver_history_days_available": rs["history_days"],
                    "receiver_data_confidence": rs["confidence"],
                    "donor_data_confidence": ds["confidence"]})
    return rows

sugg_rows = transfer_suggestions(states_all, ASOF)
sugg_df = pd.DataFrame(sugg_rows)
for c in ["donor_available_units", "receiver_shortfall_units"]:
    if c in sugg_df:
        sugg_df[c] = sugg_df[c].round(1)
save(sugg_df, "feature7_transfer_suggestions_current.csv")
print(f"current transfer suggestions: {len(sugg_df)}")
if len(sugg_df):
    print(sugg_df[["medicine_id", "from_location_id", "to_location_id", "trigger",
                   "suggested_transfer_units"]].to_string(index=False))
CHECKS["f7_current_n"] = len(sugg_df)
CHECKS["f7_receiver_rule"] = ("running low = days of stock (on_hand / forecast daily demand) < 21 "
                              "(~3 weeks of cover) AND a usable donor exists for the same "
                              "medicine: a Feature-5 overstocked site, a site holding a 30/60-day-"
                              "tier batch (with >=21d own cover), or a site holding >= 3x the "
                              "receiver's days of stock (the dataset's own imbalance criterion) "
                              "and >= 30d; suggested qty = min(donor available, shortfall); "
                              "shortfall fills the receiver back to 21 days of forecast demand")

# ---------------------------------------------------------------------------
# Feature 7 validation: replay the engine at the 15 known imbalance-case dates
# (VALIDATION_REPORT.md section C.2b) and check it finds and sizes them.
# ---------------------------------------------------------------------------
print("\n=== Feature 7 validation vs known imbalance cases ===")
ANCHOR = [
    ("I1", "MED001", "2024-11-02", "LOC01", "overstocked side", 9838, 109.2),
    ("I1", "MED001", "2024-11-02", "LOC02", "low-stock side", 0, 0.0),
    ("I1", "MED001", "2024-11-07", "LOC01", "overstocked side", 11742, 129.4),
    ("I1", "MED001", "2024-11-07", "LOC02", "low-stock side", 0, 0.0),
    ("I1", "MED001", "2024-12-15", "LOC01", "overstocked side", 16478, 101.3),
    ("I1", "MED001", "2024-12-15", "LOC02", "low-stock side", 0, 0.0),
    ("I2", "MED024", "2025-02-24", "LOC02", "overstocked side", 746, 32.7),
    ("I2", "MED024", "2025-02-24", "LOC03", "low-stock side", 0, 0.0),
    ("I2", "MED024", "2025-02-28", "LOC02", "overstocked side", 621, 26.5),
    ("I2", "MED024", "2025-02-28", "LOC03", "low-stock side", 0, 0.0),
    ("I2", "MED024", "2025-03-01", "LOC02", "overstocked side", 603, 25.7),
    ("I2", "MED024", "2025-03-01", "LOC03", "low-stock side", 0, 0.0),
    ("I3", "MED022", "2025-03-29", "LOC01", "overstocked side", 4333, 612.7),
    ("I3", "MED022", "2025-03-29", "LOC03", "low-stock side", 0, 0.0),
    ("I3", "MED022", "2025-03-31", "LOC01", "overstocked side", 4322, 623.8),
    ("I3", "MED022", "2025-03-31", "LOC03", "low-stock side", 0, 0.0),
    ("I3", "MED022", "2025-04-11", "LOC01", "overstocked side", 4227, 563.6),
    ("I3", "MED022", "2025-04-11", "LOC03", "low-stock side", 0, 0.0),
    ("I4", "MED020", "2025-07-30", "LOC01", "overstocked side", 9401, 73.5),
    ("I4", "MED020", "2025-07-30", "LOC03", "low-stock side", 0, 0.0),
    ("I4", "MED020", "2025-08-01", "LOC01", "overstocked side", 9119, 70.5),
    ("I4", "MED020", "2025-08-01", "LOC03", "low-stock side", 0, 0.0),
    ("I4", "MED020", "2025-08-04", "LOC01", "overstocked side", 8786, 68.9),
    ("I4", "MED020", "2025-08-04", "LOC03", "low-stock side", 0, 0.0),
    ("I5", "MED027", "2025-09-13", "LOC02", "overstocked side", 1277, 69.0),
    ("I5", "MED027", "2025-09-13", "LOC01", "low-stock side", 8, 0.2),
    ("I5", "MED027", "2025-09-15", "LOC02", "overstocked side", 1240, 70.3),
    ("I5", "MED027", "2025-09-15", "LOC01", "low-stock side", 0, 0.0),
    ("I5", "MED027", "2025-09-18", "LOC02", "overstocked side", 1168, 56.8),
    ("I5", "MED027", "2025-09-18", "LOC01", "low-stock side", 0, 0.0),
]
CASE_DONOR = {"I1": "LOC01", "I2": "LOC02", "I3": "LOC01", "I4": "LOC01", "I5": "LOC02"}
CASE_RECEIVER = {"I1": "LOC02", "I2": "LOC03", "I3": "LOC03", "I4": "LOC03", "I5": "LOC01"}

anchor_results, case_dates = [], []
for case, med, dstr, loc, role, oh_ref, dos_ref in ANCHOR:
    d = pd.Timestamp(dstr)
    st = combo_states_at(d, meds={med}).get((loc, med))
    if st is None:
        anchor_results.append({"case": case, "date": dstr, "location_id": loc, "role": role,
                               "on_hand_report": oh_ref, "on_hand_replayed": None,
                               "dos_report": dos_ref, "dos_replayed": None,
                               "units_match": False, "dos_match": False})
        continue
    units_ok = int(st["dd_onhand"]) == oh_ref
    dos_ok = abs(st["dos14"] - dos_ref) <= 0.15
    anchor_results.append({"case": case, "date": dstr, "location_id": loc, "role": role,
                           "on_hand_report": oh_ref, "on_hand_replayed": int(st["dd_onhand"]),
                           "dos_report": dos_ref, "dos_replayed": round(st["dos14"], 1),
                           "units_match": bool(units_ok), "dos_match": bool(dos_ok),
                           "days_of_stock_definition": "on_hand / max(0.5, mean dispensed over the prior 14 days), validator convention"})
n_anchor_ok = sum(1 for a in anchor_results if a["units_match"] and a["dos_match"])
print(f"anchor replay vs VALIDATION_REPORT numbers: {n_anchor_ok}/{len(ANCHOR)} rows match")

val_rows = []
for case, med, dstr in sorted({(c, m, d) for c, m, d, *_ in ANCHOR}, key=lambda x: (x[2], x[0])):
    d = pd.Timestamp(dstr)
    st = combo_states_at(d, meds={med})
    sugg = transfer_suggestions(st, d)
    donor_l, recv_l = CASE_DONOR[case], CASE_RECEIVER[case]
    hit = [s for s in sugg if s["from_location_id"] == donor_l and s["to_location_id"] == recv_l]
    known = hit[0] if hit else None
    val_rows.append({
        "case": case, "medicine_id": med, "case_date": dstr,
        "known_donor": donor_l, "known_receiver": recv_l,
        "known_pair_found": known is not None,
        "trigger_that_fired": known["trigger"] if known else None,
        "donor_on_hand": int(st[(donor_l, med)]["on_hand"]),
        "donor_days_of_stock_prior14": round(st[(donor_l, med)]["dos14"], 1),
        "donor_days_of_stock_forecast": round(st[(donor_l, med)]["dos_f"], 1),
        "receiver_on_hand": int(st[(recv_l, med)]["on_hand"]),
        "receiver_days_of_stock_prior14": round(st[(recv_l, med)]["dos14"], 1),
        "receiver_days_of_stock_forecast": round(st[(recv_l, med)]["dos_f"], 1),
        "suggested_transfer_units": known["suggested_transfer_units"] if known else 0,
        "sizing_arithmetic": known["shortfall_arithmetic"] if known else None,
        "other_pairs_suggested": "; ".join(
            f"{s['from_location_id']}->{s['to_location_id']} ({s['suggested_transfer_units']}u)"
            for s in sugg if not (s["from_location_id"] == donor_l and s["to_location_id"] == recv_l)),
        "donor_confidence": known["donor_data_confidence"] if known else st[(donor_l, med)]["confidence"],
        "receiver_confidence": known["receiver_data_confidence"] if known else st[(recv_l, med)]["confidence"],
        "report_criterion_3x_dos_holds": bool(
            st[(donor_l, med)]["dos14"] >= 3.0 * max(st[(recv_l, med)]["dos14"], 0.2))})
val_df = pd.DataFrame(val_rows)
save(val_df, "feature7_validation_known_cases.csv")
save(pd.DataFrame(anchor_results), "feature7_validation_anchor_numbers.csv")
n_found = int(val_df["known_pair_found"].sum())
print(val_df[["case", "case_date", "known_pair_found", "trigger_that_fired",
              "suggested_transfer_units"]].to_string(index=False))
misses = val_df[~val_df["known_pair_found"]][["case", "case_date"]].to_dict("records")
CHECKS["f7_validation"] = dict(
    anchor_rows=len(ANCHOR), anchor_matched=n_anchor_ok,
    case_dates=len(val_df), known_pair_found=n_found, misses=misses,
    donor_rule="donor = Feature 5 overstock flag OR Feature 1 30/60-day near-expiry batch "
               "(donor keeps >=21d cover) OR severe imbalance (donor days-of-stock >= 3x "
               "receiver's [floored at 0.2d] and donor >= 30d; transfer keeps 30d of cover at donor)",
    receiver_rule=CHECKS["f7_receiver_rule"],
    note="the third donor trigger generalizes the dataset's own imbalance criterion "
         "(donor >= 3x receiver days of stock) so that operationally-lean-but-not-"
         "expiry-risk imbalances (e.g. I4) are caught; which trigger fired is recorded per case")

# ===========================================================================
# Close: dataset integrity + self-checks file
# ===========================================================================
print("\n=== integrity + self-checks ===")
CHECKS["sha256_after"] = {f: sha256_of(str(Path(DATA_DIR) / f)) for f in FILES}
CHECKS["dataset_unmodified"] = all(CHECKS["sha256_before"][f] == CHECKS["sha256_after"][f] for f in FILES)
print("dataset unmodified (sha256 before == after):", CHECKS["dataset_unmodified"])
CHECKS["outputs"] = sorted(p.name for p in OUT.glob("*.csv"))
with open(OUT / "self_checks.json", "w") as f:
    json.dump(CHECKS, f, indent=1, default=str)
print("self_checks.json written.")
print("DONE")
