"""Paths, dates and tuned parameters for the pharmacy inventory module.

Every tuned value here was chosen on rolling forecast origins between
2025-01-05 and 2025-08-31 using observed data only (see
``outputs/evaluation/``). September-December 2025 was held out and is used
only to report performance.
"""
import os
from pathlib import Path

import pandas as pd

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
# PHARMACY_DATA_DIR / PHARMACY_OUTPUT_DIR point the code at another dataset (for example one
# generated with a different seed) without touching the shipped one.
DATA_DIR = Path(os.environ.get("PHARMACY_DATA_DIR", ROOT_DIR / "data"))
OUTPUT_DIR = Path(os.environ.get("PHARMACY_OUTPUT_DIR", ROOT_DIR / "outputs"))
EVALUATION_DIR = OUTPUT_DIR / "evaluation"
# Generator ground truth (expected and true daily demand). Used ONLY to score
# models in evaluate.py; never read by the forecaster, the policy or pipeline.
GROUND_TRUTH_FILE = DATA_DIR / "ground_truth" / "ground_truth_daily.csv.gz"

AS_OF = pd.Timestamp("2025-12-31")  # last day in the data = "today"
HORIZON_DAYS = 30                   # operational forecast horizon
MIN_HISTORY_DAYS = 90               # a combo is forecast once it has this much history
EPOCH = pd.Timestamp("2024-01-01")  # a Monday; time origin of the trend and week index

# ---------------------------------------------------------------------------
# Forecaster (pharmacy_inventory.forecast.DemandForecaster)
# ---------------------------------------------------------------------------
FORECAST_PARAMS = dict(
    n_harmonics=3,            # annual Fourier pairs shared by a medicine's locations
    ridge_seasonal=1.0,       # ridge penalty on the Fourier coefficients
    ridge_other=0.1,          # ridge penalty on trend / weekday coefficients
    level_window_days=42,     # recent window used to re-anchor each location's level
    level_prior_units=30.0,   # shrinkage of that level ratio toward 1 (pseudo-units)
    surge_z=3.0,              # a 7-day excess must exceed z * sqrt(expected) ...
    surge_min_excess=0.15,    # ... and 15% of expected to count as a transient surge
    surge_max_days=45,        # elevated runs longer than this are level shifts, not surges
    shift_min_weeks=4,        # a level-shift segment must last at least 4 weeks
    shift_max_count=3,        # at most 3 level shifts per location
    shift_penalty=3.0,        # BIC-style penalty multiplier (x dispersion x log n)
    shift_min_change=0.2,     # ignore shifts smaller than ~22% (|log ratio| < 0.2)
    pooling_strength=5000.0,  # shrinkage of trend/weekday/seasonal terms towards the category's (0 = off)
    tail_z=3.5,               # fast level-change test: z threshold on the window's likelihood ratio (0 = off)
    tail_min_days=7,          # shortest window tested
    tail_max_days=42,         # longest window tested
    tail_min_days_up=999,     # shortest window accepted for a RISE; 999 = rises only count as recoveries after a drop
    tail_rebound_fast=True,   # accept a rise early if it recovers part of a detected drop
    tail_rise_sustained=False, # a non-recovery rise must be elevated in every week of its window (see forecast.py)
    tail_step=7,              # window lengths tested: 7, 14, 21, ...
    tail_baseline_days=56,    # baseline the window is compared with
    tail_min_change=0.2,      # ignore changes smaller than this (|log ratio|)
    tail_phi=1.5,             # over-dispersion factor applied to the likelihood ratio
    tail_use_surge_days=True, # let flagged outbreak days count in the tail test
)

# ---------------------------------------------------------------------------
# Backtest design
# ---------------------------------------------------------------------------
BACKTEST_ORIGINS = list(pd.date_range("2025-01-05", "2025-11-30", freq="14D")) + [
    pd.Timestamp("2025-12-01")]
SELECTION_CUTOFF = pd.Timestamp("2025-09-01")  # origins before this = development set
# Origins used to calibrate forecast-error dispersion before the policy simulation.
CALIBRATION_ORIGINS = list(pd.date_range("2024-04-07", "2025-01-26", freq="7D"))

# ---------------------------------------------------------------------------
# Ordering policy
# ---------------------------------------------------------------------------
SERVICE_LEVEL = 0.95          # target probability of no stockout per review cycle
REVIEW_PERIOD_DAYS = 1        # orders can be placed every day (continuous review)
DATING_QUANTILE = 0.25        # plan new receipts with the 25th pct of observed dating
EXPIRY_BUFFER_DAYS = 14       # stock must be consumable this long before expiry
LEGACY_SAFETY_STOCK_FRAC = 0.20

# Policy simulation (digital twin) window
SIM_START = pd.Timestamp("2025-03-01")
SIM_END = pd.Timestamp("2025-12-31")
SIM_REFIT_EVERY_DAYS = 7
SIM_DELAY_PROB = 0.10         # chance an order arrives 1-4 days late (as in the data)
SIM_SEED = 20251231
SIM_COLLAPSE_START = pd.Timestamp("2025-05-01")   # demand-collapse scenarios: the day the drop begins

# ---------------------------------------------------------------------------
# Expiry alerts and transfers
# ---------------------------------------------------------------------------
EXPIRY_TIER_DAYS = (0, 30, 60)            # Critical <=0, Act now <=30, Watch <=60
WASTE_RISK_HIGH = 0.50                    # P(batch not used before expiry)
WASTE_RISK_MEDIUM = 0.15
LOW_STOCK_DAYS = 21.0                     # receiver is running low below this cover
FILL_TARGET_DAYS = 21.0                   # transfers refill the receiver to this cover
