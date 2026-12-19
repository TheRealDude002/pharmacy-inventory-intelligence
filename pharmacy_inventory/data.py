"""Loading the dataset and building the censoring-aware observation panel.

Read-only: nothing here writes to ``data/``.

Censoring
---------
``demand_daily.csv`` records units *dispensed*, which equals demand only when
the shelf did not run empty. A day is treated as **censored** (dispensing is
a lower bound on demand, not a measurement of it) when

* the combo-day is missing from ``demand_daily.csv`` (the dataset's validator
  documents that a missing combo-day means zero stock), or
* end-of-day stock is zero (the shelf ran out during the day).

The forecaster fits only uncensored days. The legacy model zero-filled
missing days, which teaches it that demand collapses after a stockout.
"""
from dataclasses import dataclass
from math import gcd

import numpy as np
import pandas as pd

from . import config

FILES = ("inventory_daily.csv", "batch_summary.csv", "demand_daily.csv")


@dataclass
class Dataset:
    inventory: pd.DataFrame   # batch-level daily ledger
    batches: pd.DataFrame     # one row per batch
    daily: pd.DataFrame       # combo-level daily view
    combos: pd.DataFrame      # one row per (location_id, medicine_id)

    @property
    def keys(self):
        return list(self.combos.index)


def load(data_dir=None) -> Dataset:
    d = config.DATA_DIR if data_dir is None else data_dir
    inv = pd.read_csv(d / "inventory_daily.csv",
                      parse_dates=["date", "expiry_date", "first_recorded_date"])
    bs = pd.read_csv(d / "batch_summary.csv",
                     parse_dates=["arrival_date", "expiry_date", "first_row_date", "last_row_date"])
    dd = pd.read_csv(d / "demand_daily.csv", parse_dates=["date"])
    inv = inv.sort_values(["batch_id", "date"], kind="stable").reset_index(drop=True)
    inv["cum_dispensed"] = inv.groupby("batch_id")["quantity_dispensed"].cumsum()
    return Dataset(inventory=inv, batches=bs, daily=dd, combos=_combo_table(inv, bs))


def pack_sizes(batches):
    """Ordering multiple per medicine: GCD of all its receipt quantities."""
    out = {}
    for med, q in batches.groupby("medicine_id")["quantity_received"]:
        p = 0
        for x in sorted(set(int(v) for v in q)):
            p = gcd(p, x)
        out[med] = p
    return out


def _combo_table(inv, bs):
    g = inv.groupby(["location_id", "medicine_id"])
    t = pd.DataFrame({
        "first_date": g["first_recorded_date"].min(),
        "lead_time_days": g["lead_time_days"].first().astype(int),
    })
    names = bs.groupby(["location_id", "medicine_id"]).agg(
        location_name=("location_name", "first"),
        medicine_name=("medicine_name", "first"),
        therapeutic_category=("therapeutic_category", "first"),
        unit_cost=("unit_cost", "median"))
    t = t.join(names)
    packs = pack_sizes(bs)
    t["pack_size"] = [packs[m] for _, m in t.index]
    dating = (bs["expiry_date"] - bs["arrival_date"]).dt.days
    dq = dating.groupby([bs["location_id"], bs["medicine_id"]]).quantile(config.DATING_QUANTILE)
    t["planning_dating_days"] = dq.reindex(t.index).round().astype(int)
    return t.sort_index()


def observed_panel(ds: Dataset, end=None) -> pd.DataFrame:
    """Full calendar per combo (first_date..end) with dispensing and censoring flags."""
    end = config.AS_OF if end is None else end
    frames = []
    dd = ds.daily.set_index(["location_id", "medicine_id", "date"]).sort_index()
    for (loc, med), row in ds.combos.iterrows():
        idx = pd.date_range(row["first_date"], end, freq="D")
        try:
            sub = dd.loc[(loc, med)].reindex(idx)
        except KeyError:
            sub = pd.DataFrame(index=idx, columns=["quantity_dispensed", "quantity_on_hand"])
        f = pd.DataFrame({
            "location_id": loc, "medicine_id": med, "date": idx,
            "dispensed": sub["quantity_dispensed"].to_numpy(dtype=float),
            "on_hand_eod": sub["quantity_on_hand"].to_numpy(dtype=float)})
        frames.append(f)
    p = pd.concat(frames, ignore_index=True)
    p["missing"] = p["dispensed"].isna()
    p["censored"] = p["missing"] | (p["on_hand_eod"] <= 0)
    p["dispensed"] = p["dispensed"].fillna(0.0)
    return p


def uncensored_observations(panel: pd.DataFrame) -> pd.DataFrame:
    obs = panel.loc[~panel["censored"], ["location_id", "medicine_id", "date", "dispensed"]]
    return obs.rename(columns={"dispensed": "y"}).reset_index(drop=True)


def zero_filled_series(ds: Dataset, loc, med, end=None) -> pd.Series:
    """Legacy convention: recorded dispensing with missing days set to 0."""
    end = config.AS_OF if end is None else end
    sub = ds.daily[(ds.daily["location_id"] == loc) & (ds.daily["medicine_id"] == med)]
    s = sub.set_index("date")["quantity_dispensed"].sort_index()
    idx = pd.date_range(ds.combos.loc[(loc, med), "first_date"], end, freq="D")
    return s.reindex(idx, fill_value=0).astype(float)


# ---------------------------------------------------------------------------
# Batch state
# ---------------------------------------------------------------------------
def batch_on_hand(ds: Dataset, as_of) -> pd.Series:
    """batch_id -> units on hand at end of ``as_of``.

    Reconstructed as received minus cumulative dispensed, which is robust to
    the dataset's documented dropped ledger rows.
    """
    inv = ds.inventory
    last = inv.loc[inv["date"] <= as_of].groupby("batch_id")["cum_dispensed"].last()
    bs = ds.batches
    oh = bs["quantity_received"].to_numpy() - last.reindex(bs["batch_id"]).fillna(0).to_numpy()
    return pd.Series(np.clip(oh, 0, None), index=bs["batch_id"].to_numpy())


def active_batches(ds: Dataset, as_of) -> pd.DataFrame:
    """Batches holding stock at end of ``as_of`` (arrived, not expired, on hand > 0)."""
    bs = ds.batches
    m = (bs["arrival_date"] <= as_of) & (bs["expiry_date"] > as_of)
    b = bs.loc[m].copy()
    b["quantity_on_hand"] = batch_on_hand(ds, as_of).reindex(b["batch_id"]).to_numpy()
    b = b.loc[b["quantity_on_hand"] > 0]
    return b.sort_values(["location_id", "medicine_id", "expiry_date", "batch_id"]).reset_index(drop=True)


def history_days(ds: Dataset, key, as_of) -> int:
    return int((as_of - ds.combos.loc[key, "first_date"]).days)


def confidence_label(days):
    if days >= 365:
        return "High"
    if days >= config.MIN_HISTORY_DAYS:
        return "Medium"
    return "Low"


def load_ground_truth(path=None) -> pd.DataFrame:
    """Generator ground truth, for scoring only."""
    p = config.GROUND_TRUTH_FILE if path is None else path
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Regenerate it with: python -m pharmacy_inventory.generator.generate "
            "--truth-only")
    return pd.read_csv(p, parse_dates=["date"])
