#!/usr/bin/env python3
# =============================================================================
#  SYNTHETIC HOSPITAL PHARMACY INVENTORY GENERATOR
#  Hospital pharmacy inventory & expiry-risk dataset - synthetic, seeded and
#  reproducible. Run: python -m pharmacy_inventory.generator.generate
#
#  This is a synthetic dataset generated for research and evaluation purposes. It does
#  not represent any real hospital, pharmacy, or patient data.
#
#  Design summary (documented in data/VALIDATION_REPORT.md):
#    - Daily batch-level ledger, 2024-01-01 .. 2025-12-31 (2 full years).
#    - 3 hospital locations, 27 medicines, 5 therapeutic categories.
#    - Demand = seasonal curves (winter antibiotics peak, bimodal respiratory,
#      slow upward drift for chronic care) x weekday pattern x Poisson noise
#      x injected epidemic outbreaks x scenario windows.
#    - Per-batch shelf life varies by category (6-38 months); ~20% of routine
#      batches arrive short-dated (50-85% of shelf life).
#    - Deliberate, cause-driven waste episodes (overordering, demand drops
#      after ordering, fixed-par ordering errors, short-dated deliveries) and
#      near-stockout episodes (late deliveries, demand spikes) are injected
#      via the SCENARIOS list below.  Cross-location imbalance test cases and
#      staggered history start dates are also injected deliberately.
#    - Realistic messiness: ~1.5% of batch-day dispensing records are missing
#      (merged into the next record and flagged), ~0.7% of rows carry a small
#      rounding error, ~0.25% of rows are flagged stock corrections (negative
#      dispensed).  All rates are documented in data/VALIDATION_REPORT.md.
#
#  Outputs:
#    <data-dir>/inventory_daily.csv   - batch-level daily ledger (main dataset)
#    <data-dir>/batch_summary.csv     - one row per batch (expiry-risk labels view)
#    <data-dir>/demand_daily.csv      - medicine+location+date aggregate view
#    <truth-dir>/truth.json           - simulation ground truth used by validate.py
#    <truth-dir>/ground_truth_daily.csv.gz - expected and true daily demand per
#        combo (used ONLY to score models in pharmacy_inventory.evaluate)
# =============================================================================

import argparse
from pathlib import Path
import json
import re
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Reproducibility & calendar
# -----------------------------------------------------------------------------
SEED = 20241207
START = date(2024, 1, 1)
END = date(2025, 12, 31)
DATES = [START + timedelta(days=i) for i in range((END - START).days + 1)]
T = len(DATES)  # 731 days
IDX = {d: i for i, d in enumerate(DATES)}

SYNTHETIC_LABEL = (
    "This is a synthetic dataset generated for research and evaluation purposes. "
    "It does not represent any real hospital, pharmacy, or patient data."
)

# -----------------------------------------------------------------------------
# Locations: (location_id, location_name, demand scale, pharmacy open date)
# -----------------------------------------------------------------------------
LOCATIONS = [
    ("LOC01", "City General Hospital", 1.25, date(2024, 1, 1)),
    ("LOC02", "Riverside District Hospital", 1.00, date(2024, 1, 1)),
    ("LOC03", "Northgate Teaching Hospital", 1.10, date(2024, 7, 1)),
]

# -----------------------------------------------------------------------------
# Medicines.
# (med_id, name, category, base_daily_demand_units_at_scale_1, pack_size,
#  shelf_life_months_mean, shelf_life_months_sd, unit_cost_usd,
#  lead_time_days, weekend_class, season_amp, season_type, drift_2yr_total)
#   weekend_class: 'outpatient' = strong weekend dip, 'ward' = mild dip,
#                  'clinical'  = very mild dip (inpatient IV use)
#   season_type:  'winter' (cold/flu), 'bimodal' (spring+autumn), 'flat'
#   drift_2yr_total: total demand growth over the 2 years (e.g. 0.20 = +20%)
# -----------------------------------------------------------------------------
MEDS = [
    # --- Antibiotics (short shelf life, winter-peaked demand) ---
    ("MED001", "Amoxicillin 500 mg capsule",      "Antibiotics",   85, 100, 12, 2.0, 0.14, 10, "outpatient", 0.95, "winter", 0.12),
    ("MED002", "Azithromycin 250 mg tablet",      "Antibiotics",   38,  60, 18, 2.0, 0.42, 14, "outpatient", 1.00, "winter", 0.14),
    ("MED003", "Cephalexin 500 mg capsule",       "Antibiotics",   44, 100, 12, 2.0, 0.28, 12, "outpatient", 0.80, "winter", 0.10),
    ("MED004", "Ciprofloxacin 500 mg tablet",     "Antibiotics",   30, 100, 24, 3.0, 0.25, 14, "outpatient", 0.55, "winter", 0.08),
    ("MED005", "Doxycycline 100 mg capsule",      "Antibiotics",   26, 100, 30, 3.0, 0.18, 12, "outpatient", 0.50, "winter", 0.09),
    ("MED006", "Co-amoxiclav 625 mg tablet",      "Antibiotics",   33,  60, 10, 2.0, 0.62, 14, "outpatient", 0.90, "winter", 0.12),
    ("MED007", "Vancomycin 500 mg vial",          "Antibiotics",    7,  25, 14, 1.0, 6.90, 14, "clinical",   0.15, "winter", 0.06),
    ("MED008", "Ceftriaxone 1 g vial",            "Antibiotics",   12,  50, 16, 2.0, 2.75, 12, "clinical",   0.30, "winter", 0.08),
    # --- Analgesics (long shelf life, mild winter bump) ---
    ("MED009", "Paracetamol 500 mg tablet",       "Analgesics",   160, 500, 36, 4.0, 0.03,  7, "outpatient", 0.22, "winter", 0.10),
    ("MED010", "Ibuprofen 400 mg tablet",         "Analgesics",    95, 500, 36, 4.0, 0.04,  7, "outpatient", 0.25, "winter", 0.10),
    ("MED011", "Diclofenac 50 mg tablet",         "Analgesics",    52, 300, 30, 3.0, 0.06, 10, "outpatient", 0.20, "winter", 0.08),
    ("MED012", "Tramadol 50 mg capsule",          "Analgesics",    28, 100, 30, 3.0, 0.19, 10, "ward",       0.15, "winter", 0.07),
    ("MED013", "Morphine sulfate 10 mg ampoule",  "Analgesics",     9,  50, 24, 2.0, 3.40, 14, "ward",       0.10, "flat",   0.07),
    # --- Cardiovascular (long shelf life, flat + upward drift) ---
    ("MED014", "Amlodipine 5 mg tablet",          "Cardiovascular", 74, 400, 36, 3.0, 0.05, 12, "ward", 0.05, "flat", 0.24),
    ("MED015", "Atorvastatin 20 mg tablet",       "Cardiovascular", 68, 300, 30, 3.0, 0.11, 12, "ward", 0.05, "flat", 0.26),
    ("MED016", "Losartan 50 mg tablet",           "Cardiovascular", 55, 300, 33, 3.0, 0.08, 14, "ward", 0.04, "flat", 0.22),
    ("MED017", "Metoprolol 50 mg tablet",         "Cardiovascular", 41, 300, 30, 3.0, 0.07, 12, "ward", 0.05, "flat", 0.20),
    ("MED018", "Furosemide 40 mg tablet",         "Cardiovascular", 47, 400, 26, 2.0, 0.04, 10, "ward", 0.06, "flat", 0.18),
    ("MED019", "Aspirin 75 mg tablet",            "Cardiovascular", 60, 500, 36, 4.0, 0.02,  7, "ward", 0.06, "flat", 0.16),
    # --- Diabetes (tablets drift up; insulin short shelf, expensive) ---
    ("MED020", "Metformin 500 mg tablet",         "Diabetes",      88, 400, 30, 3.0, 0.04, 12, "ward", 0.05, "flat", 0.20),
    ("MED021", "Gliclazide 80 mg tablet",         "Diabetes",      34, 200, 28, 2.0, 0.09, 14, "ward", 0.05, "flat", 0.18),
    ("MED022", "Insulin glargine 100 IU/mL pen",  "Diabetes",      11,  50, 16, 2.0, 21.50, 21, "ward", 0.03, "flat", 0.14),
    ("MED023", "Insulin regular 100 IU/mL vial",  "Diabetes",      14,  40, 18, 2.0,  9.80, 21, "ward", 0.03, "flat", 0.12),
    # --- Respiratory (bimodal spring/autumn peaks) ---
    ("MED024", "Salbutamol inhaler 100 mcg",      "Respiratory",   19,  40, 30, 3.0, 4.10, 14, "outpatient", 0.45, "bimodal", 0.12),
    ("MED025", "Beclometasone inhaler 100 mcg",   "Respiratory",   12,  40, 24, 3.0, 6.30, 16, "outpatient", 0.40, "bimodal", 0.10),
    ("MED026", "Prednisolone 5 mg tablet",        "Respiratory",   42, 400, 30, 3.0, 0.03, 10, "outpatient", 0.50, "bimodal", 0.12),
    ("MED027", "Montelukast 10 mg tablet",        "Respiratory",   17,  90, 24, 2.0, 0.31, 16, "outpatient", 0.55, "bimodal", 0.14),
]

WEEKDAY_PROFILE = {
    "outpatient": [1.06, 1.03, 1.01, 0.99, 0.96, 0.60, 0.45],
    "ward":       [1.02, 1.01, 1.00, 0.99, 0.98, 0.85, 0.78],
    "clinical":   [1.03, 1.02, 1.00, 1.00, 0.99, 0.92, 0.88],
}

# -----------------------------------------------------------------------------
# Deliberate scenarios.  Each entry injects a believable operational event.
#   kind=overorder    : order quantities multiplied by `mult` in window
#   kind=underorder   : order quantities multiplied by `mult` (<1) in window
#   kind=demand_drop  : demand multiplied by `factor` in window
#   kind=demand_spike : demand multiplied by `mult` in window
#   kind=short_dated  : batches arriving in window get dating = frac[0..1] x
#                       full shelf life, frac drawn U(frac[0], frac[1])
#   kind=late_delivery: the order placed nearest `start` arrives `delay_days`
#                       later than its planned lead time
#   kind=par_override : while on_hand < par_point, order fixed `order_qty`
#                       units (ordering habit decoupled from actual demand)
# Scenarios marked known_case=True are cross-location imbalance / stockout test
# cases documented in the README and VALIDATION_REPORT.
# -----------------------------------------------------------------------------
SCENARIOS = [
    # ---- Waste episode W1: Amoxicillin par-level error at City General ----
    dict(id="W1a", kind="par_override", loc="LOC01", med="MED001",
         start=date(2024, 9, 15), end=date(2025, 2, 28),
         par_point=16000, order_qty=2400,
         note="Replenishment par set from a projection that double-counted "
              "the flu season: the shelf is kept at roughly five months of "
              "stock, which cannot be consumed before the lots expire once "
              "the season ends."),
    dict(id="W1b", kind="short_dated", loc="LOC01", med="MED001",
         start=date(2024, 9, 15), end=date(2025, 2, 28), frac=(0.30, 0.45),
         note="Much of the over-ordered stock shipped with only 30-45% of "
              "shelf life remaining, so the pile-up expires in 2025."),
    # ---- Waste episode W2: Co-amoxiclav mega-tender at Riverside ----
    dict(id="W2a", kind="par_override", loc="LOC02", med="MED006",
         start=date(2025, 1, 15), end=date(2025, 5, 15),
         par_point=8000, order_qty=1200,
         note="Tender quantity entered in pieces instead of packs: far more "
              "stock arrives than demand can consume."),
    dict(id="W2b", kind="short_dated", loc="LOC02", med="MED006",
         start=date(2025, 1, 15), end=date(2025, 5, 15), frac=(0.30, 0.45),
         note="The discounted tender lots carried short remaining dating."),
    # ---- Waste episode W3: Azithromycin demand collapse after big pre-season buy ----
    dict(id="W3a", kind="overorder", loc="LOC02", med="MED002",
         start=date(2024, 12, 1), end=date(2025, 1, 31), mult=1.7,
         note="Pre-winter stock build anticipating a severe flu season."),
    dict(id="W3b", kind="demand_drop", loc="LOC02", med="MED002",
         start=date(2025, 2, 1), end=date(2025, 7, 31), factor=0.30,
         note="Milder-than-expected flu season: demand collapses for six "
              "months after the pre-season stock was already ordered, and "
              "older lots expire before they can be reached."),
    dict(id="W3c", kind="short_dated", loc="LOC02", med="MED002",
         start=date(2024, 10, 1), end=date(2025, 1, 31), frac=(0.15, 0.30),
         note="The pre-season stock arrived with only 15-30% of shelf life, "
              "so the post-season pile-up strands it."),
    # ---- Waste episode W4: Vancomycin fixed-par ordering error at Northgate ----
    dict(id="W4a", kind="par_override", loc="LOC03", med="MED007",
         start=date(2024, 8, 1), end=date(2025, 6, 30),
         par_point=3400, order_qty=1200,
         note="Ordering template left over from a discontinued surgical "
              "prophylaxis program keeps re-ordering a fixed quantity far "
              "above actual usage."),
    dict(id="W4b", kind="demand_drop", loc="LOC03", med="MED007",
         start=date(2025, 1, 1), end=date(2025, 12, 31), factor=0.55,
         note="Stewardship protocol change reduces vancomycin use; the fixed "
              "par ordering continues anyway."),
    # ---- Waste episode W5: short-dated Insulin regular par error at City General ----
    dict(id="W5a", kind="par_override", loc="LOC01", med="MED023",
         start=date(2024, 10, 15), end=date(2025, 2, 28),
         par_point=4600, order_qty=440,
         note="Cheap short-dated pens bought in bulk; the par level keeps "
              "the shelf at about seven months of stock that usage cannot "
              "consume in time."),
    dict(id="W5b", kind="short_dated", loc="LOC01", med="MED023",
         start=date(2024, 10, 15), end=date(2025, 2, 28), frac=(0.20, 0.35),
         note="Supplier closeout stock: only 20-35% of shelf life remaining "
              "on delivery."),
    # ---- Waste episode W6: short-dated Insulin glargine par error at Riverside ----
    dict(id="W6a", kind="par_override", loc="LOC02", med="MED022",
         start=date(2024, 11, 15), end=date(2025, 3, 31),
         par_point=2200, order_qty=300,
         note="Bulk purchase of discounted short-dated pens with a par level "
              "that keeps topping the shelf up."),
    dict(id="W6b", kind="short_dated", loc="LOC02", med="MED022",
         start=date(2024, 11, 15), end=date(2025, 3, 31), frac=(0.20, 0.35),
         note="Short remaining dating on the discounted pens."),
    # ---- Waste episode W7: short-dated Morphine par error at Riverside ----
    dict(id="W7a", kind="par_override", loc="LOC02", med="MED013",
         start=date(2025, 2, 1), end=date(2025, 6, 30),
         par_point=2100, order_qty=230,
         note="Bulk buy of discounted theatre-closeout morphine ampoules "
              "with a par level that keeps topping the shelf up."),
    dict(id="W7b", kind="short_dated", loc="LOC02", med="MED013",
         start=date(2025, 2, 1), end=date(2025, 6, 30), frac=(0.15, 0.30),
         note="Closeout lots carried only 15-30% of shelf life; usage cannot "
              "consume them before expiry."),
    # ---- Waste episode W8: Cephalexin demand drop at Northgate ----
    dict(id="W8a", kind="demand_drop", loc="LOC03", med="MED003",
         start=date(2025, 4, 1), end=date(2025, 9, 30), factor=0.30,
         note="Ward closure for renovation cuts demand; stock already "
              "ordered for the season sits until expiry."),
    dict(id="W8b", kind="short_dated", loc="LOC03", med="MED003",
         start=date(2024, 11, 1), end=date(2025, 3, 31), frac=(0.55, 0.75),
         note="Cephalexin ordered for the season carried 55-75% of shelf "
              "life; with demand gone, those lots expire in 2025."),
    # ---- Waste episode W9: Amoxicillin short-dated + overorder at Riverside ----
    dict(id="W9a", kind="overorder", loc="LOC02", med="MED001",
         start=date(2025, 4, 1), end=date(2025, 6, 30), mult=2.6,
         note="Bulk buy ahead of an anticipated outbreak."),
    dict(id="W9b", kind="short_dated", loc="LOC02", med="MED001",
         start=date(2025, 4, 1), end=date(2025, 6, 30), frac=(0.20, 0.35),
         note="Short-dated closeout stock included in the bulk buy."),
    # ---- Waste episode W10: Ceftriaxone par error at City General ----
    dict(id="W10a", kind="par_override", loc="LOC01", med="MED008",
         start=date(2024, 8, 1), end=date(2024, 12, 31),
         par_point=3300, order_qty=400,
         note="Bulk buy for an anticipated surgical backlog that opened "
              "later than planned; the par level keeps re-ordering."),
    dict(id="W10b", kind="short_dated", loc="LOC01", med="MED008",
         start=date(2024, 8, 1), end=date(2024, 12, 31), frac=(0.20, 0.32),
         note="The bulk lots carried short remaining dating."),
    # ---- Waste episode W12: insulin glargine par-level error at City General ----
    dict(id="W12a", kind="par_override", loc="LOC01", med="MED022",
         start=date(2024, 8, 1), end=date(2025, 1, 31),
         par_point=4600, order_qty=2000,
         note="Par level set from another hospital's template: orders keep "
              "the shelf holding more than a year of stock of a 16-month-"
              "shelf pen."),
    dict(id="W12b", kind="demand_drop", loc="LOC01", med="MED022",
         start=date(2024, 9, 1), end=date(2025, 7, 31), factor=0.50,
         note="Stepwise switch to a biosimilar pen halves demand while the "
              "wrong par level keeps refilling the shelf."),
    dict(id="W12c", kind="short_dated", loc="LOC01", med="MED022",
         start=date(2024, 8, 1), end=date(2024, 12, 31), frac=(0.45, 0.65),
         note="The over-ordered pens carried 45-65% of shelf life, so the "
              "waste lands inside the dataset window."),
    # ---- Waste episode W13: Gliclazide par error at Northgate ----
    dict(id="W13a", kind="par_override", loc="LOC03", med="MED021",
         start=date(2025, 3, 1), end=date(2025, 9, 30),
         par_point=8300, order_qty=900,
         note="Par level copied from a larger site; the shelf holds most of "
              "a year of stock of a 28-month-shelf tablet."),
    dict(id="W13b", kind="short_dated", loc="LOC03", med="MED021",
         start=date(2025, 3, 1), end=date(2025, 9, 30), frac=(0.15, 0.25),
         note="The bulk lots carried 15-25% of shelf life."),
    # ---- Waste episode W14: Vancomycin par error at City General ----
    dict(id="W14a", kind="par_override", loc="LOC01", med="MED007",
         start=date(2024, 10, 1), end=date(2025, 3, 31),
         par_point=1600, order_qty=200,
         note="Par level left from a discontinued surgical prophylaxis "
              "program."),
    dict(id="W14b", kind="short_dated", loc="LOC01", med="MED007",
         start=date(2024, 10, 1), end=date(2025, 3, 31), frac=(0.25, 0.40),
         note="The over-ordered lots carried 25-40% of shelf life."),
    # ---- Near-stockout episodes ----
    dict(id="S1a", kind="late_delivery", loc="LOC03", med="MED024",
         start=date(2025, 2, 10), delay_days=21, known_case=True,
         note="Supplier allocation shortage: delivery 21 days late."),
    dict(id="S1b", kind="demand_spike", loc="LOC03", med="MED024",
         start=date(2025, 2, 1), end=date(2025, 2, 25), mult=1.8, known_case=True,
         note="Winter asthma exacerbation surge overlaps the late delivery."),
    dict(id="S2", kind="late_delivery", loc="LOC02", med="MED022",
         start=date(2024, 8, 15), delay_days=28, known_case=True,
         note="Cold-chain shipment quarantined after a temperature excursion; "
              "28-day delay causes a stockout."),
    dict(id="S3", kind="demand_spike", loc="LOC03", med="MED009",
         start=date(2025, 1, 5), end=date(2025, 1, 25), mult=2.2, known_case=True,
         note="Influenza outbreak in the catchment area."),
    dict(id="S4", kind="late_delivery", loc="LOC01", med="MED008",
         start=date(2024, 11, 20), delay_days=14, known_case=True,
         note="Courier failure: delivery two weeks late. Absorbed by the "
              "elevated buffer stock left by W10a, so no stockout occurs - "
              "kept as a documented example of buffer absorption."),
    dict(id="S5", kind="demand_spike", loc="LOC02", med="MED001",
         start=date(2025, 1, 15), end=date(2025, 2, 5), mult=2.0, known_case=True,
         note="Community respiratory-illness outbreak."),
    # ---- Deliberate cross-location imbalance test cases ----
    #  I1 rides on W1 (LOC01 overstocked on Amoxicillin) paired with a late
    #  delivery at LOC02 in the same window.
    dict(id="I1", kind="late_delivery", loc="LOC02", med="MED001",
         start=date(2024, 10, 20), delay_days=18, known_case=True,
         note="Imbalance known case I1: while City General is overstocked on "
              "Amoxicillin (W1), Riverside waits on a late delivery."),
    dict(id="I2a", kind="overorder", loc="LOC02", med="MED024",
         start=date(2025, 3, 1), end=date(2025, 4, 15), mult=2.6, known_case=True,
         note="Imbalance known case I2: Riverside over-orders Salbutamol."),
    # I2b = S1a/S1b (Northgate short on Salbutamol in the same period).
    dict(id="I3", kind="underorder", loc="LOC03", med="MED022",
         start=date(2025, 1, 1), end=date(2025, 3, 31), mult=0.40, known_case=True,
         note="Imbalance known case I3: new Northgate pharmacy under-orders "
              "insulin glargine while City General holds a comfortable level."),
    dict(id="I4a", kind="overorder", loc="LOC01", med="MED020",
         start=date(2025, 6, 1), end=date(2025, 7, 31), mult=2.4, known_case=True,
         note="Imbalance known case I4: City General over-orders Metformin on "
              "top of a demand drop (W6 pair is insulin; this metformin "
              "overorder is standalone)."),
    dict(id="I4b", kind="late_delivery", loc="LOC03", med="MED020",
         start=date(2025, 6, 20), delay_days=16, known_case=True,
         note="Imbalance known case I4: Northgate Metformin delivery late in "
              "the same window."),
    dict(id="I5a", kind="overorder", loc="LOC02", med="MED027",
         start=date(2025, 8, 1), end=date(2025, 9, 30), mult=2.2, known_case=True,
         note="Imbalance known case I5: Riverside over-orders Montelukast."),
    dict(id="I5b", kind="underorder", loc="LOC01", med="MED027",
         start=date(2025, 8, 1), end=date(2025, 9, 30), mult=0.45, known_case=True,
         note="Imbalance known case I5: City General under-orders Montelukast "
              "in the same window."),
    # ---- Staggered history: formulary additions after 2024-01-01 ----
    dict(id="H1", kind="intro", loc="LOC02", med="MED027", start=date(2024, 10, 1),
         note="New formulary addition at Riverside (2024-10-01)."),
    dict(id="H2", kind="intro", loc="LOC03", med="MED022", start=date(2025, 1, 15),
         note="Insulin glargine added at Northgate after its 2024-07-01 "
              "opening (2025-01-15)."),
    dict(id="H3", kind="intro", loc="LOC03", med="MED006", start=date(2025, 3, 1),
         note="Co-amoxiclav added at Northgate (2025-03-01)."),
    dict(id="H4", kind="intro", loc="LOC02", med="MED026", start=date(2025, 5, 1),
         note="Prednisolone added at Riverside (2025-05-01)."),
    dict(id="H5", kind="intro", loc="LOC01", med="MED007", start=date(2024, 4, 1),
         note="Vancomycin added at City General (2024-04-01)."),
    dict(id="H6", kind="intro", loc="LOC01", med="MED025", start=date(2024, 10, 1),
         note="Beclometasone inhaler added at City General (2024-10-01)."),
]

# -----------------------------------------------------------------------------
# Chronic near-expiry supply lines ("closeout" discount distributor).
# Riverside (LOC02) buys selected lines from a discount distributor: a given
# fraction of its orders on those lines arrive with only 21-55 days of shelf
# life remaining, and staff order ~60% extra because the price is heavily
# discounted.  FEFO consumption cannot always clear such lots, so a realistic
# share of these batches expires unused.  This is the chronic (non-episode)
# waste driver and it also differentiates LOC02's waste profile from the
# other sites.  Value = per-order probability of a closeout lot.
# -----------------------------------------------------------------------------
CLOSEOUT_LINES = {
    ("LOC01", "MED003"): 0.45,  # Cephalexin
    ("LOC01", "MED010"): 0.45,  # Ibuprofen
    ("LOC01", "MED024"): 0.45,  # Salbutamol
    ("LOC02", "MED001"): 0.45,  # Amoxicillin
    ("LOC02", "MED002"): 0.45,  # Azithromycin
    ("LOC02", "MED006"): 0.45,  # Co-amoxiclav
    ("LOC02", "MED008"): 0.45,  # Ceftriaxone
    ("LOC02", "MED009"): 0.45,  # Paracetamol
    ("LOC02", "MED010"): 0.45,  # Ibuprofen
    ("LOC02", "MED020"): 0.45,  # Metformin
    ("LOC02", "MED024"): 0.45,  # Salbutamol
    ("LOC03", "MED001"): 0.45,  # Amoxicillin
    ("LOC03", "MED009"): 0.45,  # Paracetamol
    ("LOC03", "MED010"): 0.45,  # Ibuprofen
    ("LOC03", "MED020"): 0.45,  # Metformin
    ("LOC03", "MED024"): 0.45,  # Salbutamol
}
CLOSEOUT_DATING_DAYS = (21, 55)   # absolute remaining-shelf-life range
CLOSEOUT_STOCKUP = 1.6            # staff order ~60% extra on discounted lots

# =============================================================================
# Demand model helpers
# =============================================================================
def _circ_gauss(doy, center, width):
    d = abs(doy - center)
    d = min(d, 365 - d)
    return math.exp(-((d / width) ** 2))

def seasonal_factor(med_row, d):
    """Seasonality multiplier for medicine row at date d."""
    amp, stype = med_row["season_amp"], med_row["season_type"]
    doy = d.timetuple().tm_yday
    if stype == "winter":
        return 1.0 + amp * _circ_gauss(doy, 20, 42)
    if stype == "bimodal":
        return 1.0 + amp * (_circ_gauss(doy, 105, 30) + _circ_gauss(doy, 263, 30))
    return 1.0 + amp * _circ_gauss(doy, 20, 42)  # 'flat' meds keep a tiny bump

def build_outbreaks(rng):
    """Random multi-day epidemic outbreaks (demand bumps) per winter."""
    outbreaks = []
    w1_starts = [date(2024, 1, 1) + timedelta(days=int(x))
                 for x in rng.uniform(0, 55, size=6)]
    w2_starts = [date(2024, 11, 20) + timedelta(days=int(x))
                 for x in rng.uniform(0, 110, size=8)]
    summer_starts = [date(2024, 7, 1) + timedelta(days=int(x))
                     for x in rng.uniform(0, 60, size=4)]
    summer2_starts = [date(2025, 7, 1) + timedelta(days=int(x))
                      for x in rng.uniform(0, 60, size=4)]
    for start in w1_starts + w2_starts:
        outbreaks.append((start, int(rng.integers(9, 19)),
                          float(rng.uniform(1.35, 2.10))))
    for start in summer_starts + summer2_starts:
        if rng.random() < 0.5:
            outbreaks.append((start, int(rng.integers(7, 14)),
                              float(rng.uniform(1.20, 1.55))))
    return outbreaks

def outbreak_factor(outbreaks, combo_key, d):
    f = 1.0
    for (start, dur, peak) in outbreaks:
        if start <= d <= start + timedelta(days=dur):
            u = (d - start).days / dur
            f *= 1.0 + (peak - 1.0) * math.sin(math.pi * u) ** 0.7
    return f

# =============================================================================
# Simulation
# =============================================================================
def shelf_life_days(med_row, rng):
    months = max(6.0, rng.normal(med_row["shelf_mu"], med_row["shelf_sd"]))
    return int(round(months * 30.44))

def simulate_combo(med_row, loc_row, combo_start, scen_by_combo, outbreaks, rng):
    """Simulate one medicine+location combination over the calendar.

    Returns dict with rows, batch records, writeoffs, unmet demand series and
    daily combo-level recorded dispensed / on-hand / true-demand series.
    """
    med, med_name, cat = med_row["med_id"], med_row["name"], med_row["category"]
    loc, loc_name = loc_row["loc_id"], loc_row["loc_name"]
    pack = med_row["pack"]
    base_demand = med_row["base_demand"] * loc_row["scale"] * rng.uniform(0.85, 1.15)
    lead = max(3, int(round(med_row["lead_days"] * loc_row["lead_jit"])))
    wd = WEEKDAY_PROFILE[med_row["weekend_class"]]
    cover_days = rng.uniform(28, 40)
    base_mult = rng.uniform(1.10, 1.35)
    review_offset = int(rng.integers(0, 7))
    delay_noise_p = 0.06

    key = (loc, med)
    scen = scen_by_combo.get(key, [])

    # Precompute expected demand lambda per day (no count noise).
    lam = np.zeros(T)
    t0 = IDX[combo_start]
    outbreaks_c = outbreaks[key] if key in outbreaks else []
    for i in range(t0, T):
        d = DATES[i]
        f = base_demand
        f *= (1.04) ** (i / 365.0)                       # hospital growth
        f *= (1.0 + med_row["drift"] * (i / (T - 1)))    # category drift
        f *= wd[d.weekday()]
        f *= seasonal_factor(med_row, d)
        f *= outbreak_factor(outbreaks_c, key, d)
        for s in scen:
            if s["kind"] == "demand_drop" and s["start"] <= d <= s["end"]:
                f *= s["factor"]
            elif s["kind"] == "demand_spike" and s["start"] <= d <= s["end"]:
                f *= s["mult"]
        lam[i] = f

    # ---- state ----
    active = []       # live batches: dicts
    pending = []      # open purchase orders
    rows = []         # ledger rows
    batch_recs = []   # per-batch summary
    writeoffs = []    # expiry write-off events
    batch_seq = 0
    unmet = np.zeros(T)
    rec_disp = np.zeros(T)    # recorded combo dispensed (post noise)
    on_hand = np.zeros(T)     # end-of-day combo total on hand
    true_dem = np.zeros(T)    # sampled true demand (before cap / noise)

    def scen_active(kind, d):
        return [s for s in scen if s["kind"] == kind and s["start"] <= d <= s["end"]]

    def dating_frac(d):
        fr = [s for s in scen if s["kind"] == "short_dated"
              and s["start"] <= d <= s["end"]]
        if fr:
            lo, hi = fr[0]["frac"]
            return float(rng.uniform(lo, hi)), ["SHORTDATED"]
        if rng.random() < 0.20:
            return float(rng.uniform(0.50, 0.85)), ["SHORTDATED"]
        return float(rng.uniform(0.88, 1.00)), []

    def place_order(d, trailing, avail_total):
        nonlocal batch_seq
        # quantity
        tags = []
        mult = base_mult
        for s in scen_active("overorder", d):
            mult *= s["mult"]; tags.append(s["id"])
        for s in scen_active("underorder", d):
            mult *= s["mult"]; tags.append(s["id"])
        pars = scen_active("par_override", d)
        if pars:
            p = pars[0]
            if avail_total < p["par_point"]:
                qty = int(math.ceil(p["order_qty"] / pack) * pack)
                tags.append(p["id"])
                size_reason = "par_override"
            else:
                return
        else:
            target = trailing * cover_days * mult
            size = target - avail_total
            if size < pack:
                return
            qty = int(math.ceil(size / pack) * pack)
            size_reason = "reorder"
        # dating (supplier confirms remaining shelf life when the order is placed)
        fr, dtags = dating_frac(d)
        tags += dtags
        # lead time + delays
        delay = 0
        for s in scen:
            if s["kind"] == "late_delivery" and abs((d - s["start"]).days) <= 3:
                delay += s["delay_days"]; tags.append(s["id"])
        if rng.random() < delay_noise_p:
            delay += int(rng.integers(1, 5))
        arrival = d + timedelta(days=lead + delay)
        if arrival > END:
            return  # order falls outside the dataset window; not recorded
        shelf = shelf_life_days(med_row, rng)
        dating_days = max(45, int(round(shelf * fr)))
        # chronic closeout supply line: very short dating, staff stock up
        cl = CLOSEOUT_LINES.get((loc, med), 0.0)
        if cl and rng.random() < cl:
            dating_days = int(rng.integers(*CLOSEOUT_DATING_DAYS))
            qty = int(math.ceil(qty * CLOSEOUT_STOCKUP / pack) * pack)
            tags.append("CLOSEOUT")
        pending.append(dict(arrival=arrival, qty=qty, dating_days=dating_days,
                            shelf_days=shelf, tags=sorted(set(tags)),
                            order_date=d, reason=size_reason))

    # first stock batch on the combo start date
    first_qty = int(math.ceil((lam[t0] * 40) / pack) * pack)
    shelf0 = shelf_life_days(med_row, rng)
    fr0, dt0 = dating_frac(combo_start)
    dd0 = max(45, int(round(shelf0 * fr0)))
    pending.append(dict(arrival=combo_start, qty=first_qty, dating_days=dd0,
                        shelf_days=shelf0, tags=["INITIAL"] + dt0,
                        order_date=combo_start, reason="initial"))

    trailing = lam[t0]  # seeded with expected demand until real data accrues

    for i in range(t0, T):
        d = DATES[i]
        # 1) receive arrivals
        due = [o for o in pending if o["arrival"] == d]
        if due:
            pending = [o for o in pending if o["arrival"] != d]
            for o in due:
                batch_seq += 1
                b = dict(batch_id=f"{loc}-{med}-B{batch_seq:03d}",
                         loc=loc, med=med, arrival=d,
                         expiry=d + timedelta(days=o["dating_days"]),
                         received=o["qty"], qty=o["qty"],
                         cost=round(med_row["cost"] * float(rng.uniform(0.92, 1.08)), 4),
                         dating=o["dating_days"] / o["shelf_days"],
                         shelf_days=o["shelf_days"],
                         tags=o["tags"], reason=o["reason"])
                active.append(b)
        # 2) expire batches whose expiry date is today (written off, no row today)
        still = []
        for b in active:
            if b["expiry"] <= d:
                if b["qty"] > 0:
                    writeoffs.append(dict(batch_id=b["batch_id"], expiry_date=b["expiry"],
                                          qty=b["qty"], value=round(b["qty"] * b["cost"], 2),
                                          tags=b["tags"]))
                batch_recs.append((b, "expired_unused"))
            else:
                still.append(b)
        active = still
        # 3) dispense (FEFO across batches by expiry, then arrival)
        n_true = int(rng.poisson(lam[i]))
        true_dem[i] = n_true
        remaining_need = n_true
        day_rows = []
        active.sort(key=lambda b: (b["expiry"], b["arrival"], b["batch_id"]))
        for b in active:
            if remaining_need <= 0:
                break
            take = min(remaining_need, b["qty"])
            rec = float(take)
            # entry noise / stock corrections are booked on the recorded side
            r = rng.random()
            if r < 0.007 and take >= 1:
                noise = int(rng.choice([-2, -1, 1, 2], p=[0.2, 0.3, 0.3, 0.2]))
                rec = min(max(take + noise, 0), b["qty"])
                day_rows.append([b, rec, "entry_amended"])
            elif r < 0.0095 and b["qty"] - take >= 0 and take >= 0:
                # found stock / return booked as a negative dispensing record
                rec = -int(rng.integers(1, 4))
                day_rows.append([b, rec, "stock_correction"])
            else:
                day_rows.append([b, rec, "normal"])
            remaining_need -= take
        # rows for batches that dispensed nothing today but are still on hand
        touched = {id(x[0]) for x in day_rows}
        for b in active:
            if id(b) not in touched and b["qty"] > 0:
                day_rows.append([b, 0.0, "normal"])
        # commit recorded state
        for (b, rec, flag) in day_rows:
            b["qty"] -= rec
            if b["qty"] < 0:  # safety clamp (should not occur)
                rec += b["qty"]; b["qty"] = 0.0
            rec_disp[i] += rec
            rows.append(dict(date=d, location_id=loc, location_name=loc_name,
                             medicine_id=med, medicine_name=med_name,
                             therapeutic_category=cat, batch_id=b["batch_id"],
                             expiry_date=b["expiry"],
                             quantity_received=int(b["received"]) if d == b["arrival"] else 0,
                             quantity_dispensed=int(round(rec)),
                             quantity_on_hand=int(round(b["qty"])),
                             unit_cost=b["cost"], lead_time_days=lead,
                             first_recorded_date=combo_start, record_flag=flag,
                             _b=b))
        unmet[i] = max(0, remaining_need)
        on_hand[i] = sum(b["qty"] for b in active)
        # retire exhausted batches (record them as fully used up)
        used = [b for b in active if b["qty"] <= 0]
        for b in used:
            batch_recs.append((b, "used_up"))
        active = [b for b in active if b["qty"] > 0]
        # 4) weekly review & ordering (uses recorded demand)
        if (i - t0 - review_offset) % 7 == 0 and i > t0 + 7:
            w = max(1, min(28, i - t0))
            trailing = max(0.5 * float(lam[max(0, i - 28):i + 1].mean()),
                           float(rec_disp[max(0, i - w):i + 1].mean() if i >= t0 + w else trailing))
            horizon = lead + 10
            pipeline = sum(o["qty"] for o in pending
                           if (o["arrival"] - d).days <= horizon)
            avail = on_hand[i] + pipeline
            reorder_point = trailing * horizon
            if avail < reorder_point or scen_active("par_override", d):
                place_order(d, trailing, avail)

    # end of window: anything still active is 'active_at_dataset_end'
    for b in active:
        batch_recs.append((b, "active_at_dataset_end"))

    return dict(rows=rows, batches=batch_recs, writeoffs=writeoffs,
                unmet=unmet, rec_disp=rec_disp, on_hand=on_hand,
                true_dem=true_dem, lam=lam, t0=t0, lead=lead)


# =============================================================================
# Assembly & outputs
# =============================================================================
def build_tables(rng):
    med_rows = []
    for (mid, name, cat, base, pack, mu, sd, cost, lead, wclass,
         amp, stype, drift) in MEDS:
        med_rows.append(dict(med_id=mid, name=name, category=cat,
                             base_demand=base, pack=pack, shelf_mu=mu,
                             shelf_sd=sd, cost=cost, lead_days=lead,
                             weekend_class=wclass, season_amp=amp,
                             season_type=stype, drift=drift))
    loc_rows = []
    for (lid, lname, scale, open_d) in LOCATIONS:
        loc_rows.append(dict(loc_id=lid, loc_name=lname, scale=scale,
                             open_date=open_d,
                             lead_jit=float(rng.uniform(0.9, 1.2))))
    return med_rows, loc_rows


def build_combos(med_rows, loc_rows):
    intro = {}
    for s in SCENARIOS:
        if s["kind"] == "intro":
            intro[(s["loc"], s["med"])] = s["start"]
    combos = []
    for lr in loc_rows:
        for mr in med_rows:
            start = max(lr["open_date"], intro.get((lr["loc_id"], mr["med_id"]), START))
            combos.append((mr, lr, start))
    return combos


def apply_missingness(df, p, rng):
    """Drop interior per-batch records with probability p; merge each dropped
    record's dispensed quantity into the next remaining record of the same
    batch (a delayed entry, as in real dispensing logs) and flag it."""
    df = df.sort_values(["batch_id", "date"], kind="stable").reset_index(drop=True)
    n = len(df)
    drop = np.zeros(n, dtype=bool)
    flags = df["record_flag"].to_numpy().astype(object).copy()
    disp = df["quantity_dispensed"].to_numpy(dtype=float).copy()
    bids = df["batch_id"].to_numpy()
    i = 0
    while i < n:
        j = i
        while j < n and bids[j] == bids[i]:
            j += 1
        g = j - i                      # group length (rows of one batch)
        for k in range(1, g - 1):      # interior records only
            if rng.random() < p:
                drop[i + k] = True
        carry = 0.0
        for k in range(g):
            r = i + k
            if drop[r]:
                carry += disp[r]
            else:
                if carry != 0:  # also merge dropped negative (return) records
                    disp[r] += carry
                    flags[r] = ("delayed_entry" if flags[r] == "normal"
                                else "delayed_entry+stock_correction")
                    carry = 0.0
        i = j
    df["quantity_dispensed"] = np.round(disp).astype(int)
    df["record_flag"] = flags
    return df[~drop].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(
        description="Generate the SYNTHETIC hospital pharmacy inventory dataset.")
    pkg = Path(__file__).resolve().parents[2]
    ap.add_argument("--data-dir", default=str(pkg / "data"),
                    help="where the three dataset CSVs are written")
    ap.add_argument("--truth-dir", default=str(pkg / "data" / "ground_truth"),
                    help="where truth.json and ground_truth_daily.csv.gz are written")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="random seed (default: the seed of the shipped dataset); a different seed gives "
                         "a different world with the same scenario schedule")
    ap.add_argument("--truth-only", action="store_true",
                    help="regenerate only the ground-truth files (dataset CSVs untouched)")
    args = ap.parse_args()
    out = args.truth_dir
    import os
    os.makedirs(out, exist_ok=True)
    pd_path = args.data_dir
    os.makedirs(pd_path, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    med_rows, loc_rows = build_tables(rng)
    med_by_id = {m["med_id"]: m for m in med_rows}
    loc_by_id = {l["loc_id"]: l for l in loc_rows}

    scen_by_combo = {}
    for s in SCENARIOS:
        if s["kind"] == "intro":
            continue
        scen_by_combo.setdefault((s["loc"], s["med"]), []).append(s)

    outbreaks_master = build_outbreaks(rng)
    combos = build_combos(med_rows, loc_rows)

    all_rows, combo_truth, res_by_combo, ob_by_combo = [], {}, {}, {}
    for (mr, lr, start) in combos:
        key = (lr["loc_id"], mr["med_id"])
        # epidemic outbreak subset per combo (stronger for seasonal meds)
        keep_p = 0.65 if mr["season_amp"] >= 0.3 else 0.30
        ob = [o for o in outbreaks_master if rng.random() < keep_p]
        res = simulate_combo(mr, lr, start, scen_by_combo,
                             {key: ob}, rng)
        res_by_combo[key] = res
        ob_by_combo[key] = ob
        all_rows.extend(res["rows"])
        combo_truth[f"{lr['loc_id']}-{mr['med_id']}"] = dict(
            first_recorded_date=str(start),
            history_days=(END - start).days + 1,
            lead_time_days=res["lead"],
            n_batches=len(res["batches"]),
            unmet_demand_units=float(res["unmet"].sum()))

    df = pd.DataFrame(all_rows).drop(columns=["_b"])
    n_rows_raw = len(df)
    df = apply_missingness(df, 0.015, rng)

    # ------------------------------------------------------------------
    # batch summary (one row per batch)
    # ------------------------------------------------------------------
    disp_sum = df.groupby("batch_id")["quantity_dispensed"].sum()
    last_row = (df.sort_values("date").groupby("batch_id").last())
    first_row = (df.sort_values("date").groupby("batch_id").first())
    bsum = []
    batch_iter = []
    for key, res in res_by_combo.items():
        for (b, status) in res["batches"]:
            batch_iter.append((b, status))
    for (b, status) in batch_iter:
        bid = b["batch_id"]
        wo = next((w for w in _find_writeoffs(res_by_combo, bid)), None)
        last_q = int(round(b["qty"]))
        bsum.append(dict(
            batch_id=bid, location_id=b["loc"],
            location_name=loc_by_id[b["loc"]]["loc_name"],
            medicine_id=b["med"], medicine_name=med_by_id[b["med"]]["name"],
            therapeutic_category=med_by_id[b["med"]]["category"],
            arrival_date=b["arrival"], expiry_date=b["expiry"],
            shelf_life_days=b["shelf_days"],
            dating_fraction=round(b["dating"], 3),
            quantity_received=int(b["received"]),
            quantity_dispensed_total=int(disp_sum.get(bid, 0)),
            quantity_on_hand_final=last_q,
            status=status,
            expired_quantity=int(wo["qty"]) if wo else 0,
            expired_value_usd=float(wo["value"]) if wo else 0.0,
            scenario_tags=";".join(b["tags"]),
            first_row_date=first_row.loc[bid, "date"] if bid in first_row.index else None,
            last_row_date=last_row.loc[bid, "date"] if bid in last_row.index else None,
            unit_cost=b["cost"]))
    bdf = pd.DataFrame(bsum)

    # ------------------------------------------------------------------
    # combo-day aggregate view
    # ------------------------------------------------------------------
    adf = (df.groupby(["date", "location_id", "medicine_id"], as_index=False)
             .agg(therapeutic_category=("therapeutic_category", "first"),
                  quantity_received=("quantity_received", "sum"),
                  quantity_dispensed=("quantity_dispensed", "sum"),
                  quantity_on_hand=("quantity_on_hand", "sum"),
                  active_batch_count=("batch_id", "nunique")))

    # ------------------------------------------------------------------
    # truth.json (ground truth used by the validator)
    # ------------------------------------------------------------------
    waste_rows = bdf[bdf["status"] == "expired_unused"]
    by_tag = {}
    for _, r in waste_rows.iterrows():
        tags = [t for t in r["scenario_tags"].split(";") if t]
        prim = next((t for t in tags if re.match(r"^[WSI]\d", t)), None)
        if prim is None:
            g = ("closeout" if "CLOSEOUT" in tags else
                 "routine_short_dated" if "SHORTDATED" in tags else
                 "routine" if tags else "routine")
        else:
            g = prim
        e = by_tag.setdefault(g, dict(batches=0, units=0.0, value=0.0))
        e["batches"] += 1
        e["units"] += float(r["expired_quantity"])
        e["value"] += float(r["expired_value_usd"])

    snaps = {}
    for s in [date(2024, 6, 30), date(2025, 3, 31), date(2025, 9, 30)]:
        sub = df[df["date"] == s]
        bl = []
        for _, r in sub.iterrows():
            bl.append(dict(batch_id=r["batch_id"],
                           days_to_expiry=(r["expiry_date"] - s).days,
                           quantity_on_hand=int(r["quantity_on_hand"])))
        wo30 = [w for w in _all_writeoffs(res_by_combo)
                if 0 < (s - w["expiry_date"]).days <= 30]
        snaps[str(s)] = dict(
            active_batches=len(bl),
            days_to_expiry=[x["days_to_expiry"] for x in bl],
            expired_in_prior_30d=dict(batches=len(wo30),
                                      units=sum(w["qty"] for w in wo30)))

    known_case_stats = {}
    for s in SCENARIOS:
        if s["kind"] in ("late_delivery", "demand_spike") and s.get("known_case"):
            key = (s["loc"], s["med"])
            res = res_by_combo[key]
            i0 = IDX.get(s["start"], IDX[START])
            w0 = max(res["t0"], i0 - 10)
            w1 = min(T - 1, i0 + (s.get("delay_days", 0) or 0) + 15)
            oh = res["on_hand"][w0:w1 + 1]
            rd = res["rec_disp"][max(0, i0 - 14):i0 + 1]
            mean14 = float(rd.mean()) if len(rd) else 1.0
            dos = oh / max(mean14, 0.5)  # days of stock
            known_case_stats[s["id"]] = dict(
                loc=s["loc"], med=s["med"],
                window=[str(DATES[w0]), str(DATES[w1])],
                min_on_hand_units=round(float(oh.min()), 1),
                min_days_of_stock=round(float(dos.min()), 1),
                days_on_hand_zero=int((oh < 0.5).sum()),
                note=s.get("note", ""))

    truth = dict(
        synthetic_label=SYNTHETIC_LABEL, seed=args.seed,
        granularity="daily", date_range=[str(START), str(END)],
        n_rows_final=int(len(df)), n_rows_before_missingness=int(n_rows_raw),
        n_batches=int(len(bdf)),
        missing_record_rate=0.015, entry_noise_rate=0.007,
        stock_correction_rate=0.0025,
        scenarios=[dict(id=s["id"], kind=s["kind"], loc=s.get("loc"),
                        med=s.get("med"),
                        start=str(s["start"]),
                        end=str(s.get("end")) if s.get("end") else None,
                        note=s.get("note", "")) for s in SCENARIOS],
        closeout_lines={f"{k[0]}-{k[1]}": v for k, v in CLOSEOUT_LINES.items()},
        waste=dict(total_batches=int(len(bdf)),
                   expired_unused_batches=int(len(waste_rows)),
                   expired_unused_pct=round(100.0 * len(waste_rows) / max(1, len(bdf)), 2),
                   units=float(waste_rows["expired_quantity"].sum()),
                   value_usd=round(float(waste_rows["expired_value_usd"].sum()), 2),
                   by_cause=by_tag),
        batch_tags={r["batch_id"]: r["scenario_tags"]
                    for _, r in bdf.iterrows()},
        shelf_life_days_by_category={
            cat: [int(x) for x in
                  bdf[bdf["therapeutic_category"] == cat]["shelf_life_days"]]
            for cat in sorted(bdf["therapeutic_category"].unique())},
        snapshots=snaps, known_case_stats=known_case_stats,
        combos=combo_truth,
        batch_statuses=bdf["status"].value_counts().to_dict())
    with open(f"{out}/truth.json", "w") as f:
        json.dump(truth, f, indent=1, default=str)

    # ------------------------------------------------------------------
    # write CSVs
    # ------------------------------------------------------------------
    df = df[["date", "location_id", "location_name", "medicine_id",
             "medicine_name", "therapeutic_category", "batch_id",
             "expiry_date", "quantity_received", "quantity_dispensed",
             "quantity_on_hand", "unit_cost", "lead_time_days",
             "first_recorded_date", "record_flag"]]
    df = df.sort_values(["date", "location_id", "medicine_id", "batch_id"])
    if not args.truth_only:
        df.to_csv(f"{pd_path}/inventory_daily.csv", index=False, lineterminator="\n")
        bdf.to_csv(f"{pd_path}/batch_summary.csv", index=False, lineterminator="\n")
        adf.to_csv(f"{pd_path}/demand_daily.csv", index=False, lineterminator="\n")
    gt = ground_truth_daily(res_by_combo, ob_by_combo, scen_by_combo)
    gt.to_csv(f"{out}/ground_truth_daily.csv.gz", index=False, float_format="%.4f", lineterminator="\n")

    print(SYNTHETIC_LABEL)
    print(f"rows: {len(df)} (before missingness: {n_rows_raw})")
    print(f"batches: {len(bdf)}  statuses: {truth['batch_statuses']}")
    print(f"waste: {len(waste_rows)} batches = {truth['waste']['expired_unused_pct']}% "
          f"of batches, {truth['waste']['units']:.0f} units, "
          f"${truth['waste']['value_usd']:.0f}")
    print(f"by cause: {json.dumps(by_tag)}")
    print(f"flag counts: {df['record_flag'].value_counts().to_dict()}")


def ground_truth_daily(res_by_combo, ob_by_combo, scen_by_combo):
    """Per combo-day expected demand (lambda), sampled true demand and the
    multiplicative shock factors. Pure bookkeeping: no random draws, so the
    dataset is identical with or without it.

    expected_demand_structural = lambda / outbreak / spike: the part of the
    expected demand that is forecastable in principle (seasonality, weekday,
    trend, persistent level changes); outbreak and spike timing is not.
    """
    rows = []
    for (loc, med), res in res_by_combo.items():
        ob = ob_by_combo.get((loc, med), [])
        scen = scen_by_combo.get((loc, med), [])
        for i in range(res["t0"], T):
            d = DATES[i]
            of = outbreak_factor(ob, (loc, med), d)
            drop = spike = 1.0
            for s in scen:
                if s["kind"] == "demand_drop" and s["start"] <= d <= s["end"]:
                    drop *= s["factor"]
                elif s["kind"] == "demand_spike" and s["start"] <= d <= s["end"]:
                    spike *= s["mult"]
            lam = float(res["lam"][i])
            rows.append((d, loc, med, lam, lam / of / spike, float(res["true_dem"][i]),
                         float(res["unmet"][i]), of, drop, spike))
    return pd.DataFrame(rows, columns=[
        "date", "location_id", "medicine_id", "expected_demand",
        "expected_demand_structural", "true_demand", "unmet_demand",
        "outbreak_factor", "drop_factor", "spike_factor"])


def _all_writeoffs(res_by_combo):
    for res in res_by_combo.values():
        for w in res["writeoffs"]:
            yield w


def _find_writeoffs(res_by_combo, batch_id):
    return [w for w in _all_writeoffs(res_by_combo)
            if w["batch_id"] == batch_id]


if __name__ == "__main__":
    main()
