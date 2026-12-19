"""Controlled bench for level-change detection.

Injects a step change into the observed demand of otherwise ordinary site-medicine
pairs (drops by binomial thinning, rises by adding Poisson demand), then forecasts
30 days at several points after the change and scores against the true post-change
structural demand. No-change controls measure what false alarms cost.

    python experiments/level_change_bench.py            # all variants
    python experiments/level_change_bench.py base tailA # chosen variants
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pharmacy_inventory import config, data as D
from pharmacy_inventory.forecast import DemandForecaster

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "assessment"
OFFSETS = (-14, 7, 14, 28, 56, 84)          # origin = change date - 1 + offset
DROP_PAIRS = {("LOC02", "MED002"), ("LOC03", "MED007"), ("LOC03", "MED003"), ("LOC01", "MED022")}
VARIANTS = {
    "base":     dict(tail_z=0.0),                # no fast test (the earlier default)
    "tail3.0":  dict(tail_z=3.0),
    "tail3.5":  dict(tail_z=3.5),
    "tail4.0":  dict(tail_z=4.0),
    "tail3.5ns": dict(tail_z=3.5, tail_use_surge_days=False),
    "tailAny":  dict(tail_z=3.5, tail_min_days_up=7, tail_rebound_fast=False),
    "dropsOnly": dict(tail_z=3.5, tail_min_days_up=999, tail_rebound_fast=False),
    "rebound":  dict(tail_z=3.5, tail_min_days_up=28, tail_rebound_fast=True),
    "final":    dict(tail_z=3.5, tail_min_days_up=999, tail_rebound_fast=True),
    "sustained": dict(tail_z=3.5, tail_min_days_up=28, tail_rebound_fast=True, tail_rise_sustained=True),
    "sustained35": dict(tail_z=3.5, tail_min_days_up=35, tail_rebound_fast=True, tail_rise_sustained=True),
    "rebound42": dict(tail_z=3.5, tail_min_days_up=42, tail_rebound_fast=True),
    "win21":    dict(level_window_days=21),
    "minwk2":   dict(shift_min_weeks=2),
}


def episodes(ds, seed=11):
    rng = np.random.default_rng(seed)
    pairs = [k for k in ds.keys if k not in DROP_PAIRS
             and ds.combos.loc[k, "first_date"] <= pd.Timestamp("2024-07-01")]
    out = []
    for kind, factors, n in (("drop", (0.4, 0.5, 0.6), 24), ("rise", (1.5, 1.8, 2.2), 24),
                             ("rebound", (0.4, 0.5, 0.6), 24), ("none", (1.0,), 24)):
        for i in range(n):
            out.append(dict(kind=kind, pair=pairs[rng.integers(len(pairs))], factor=float(rng.choice(factors)),
                            T=pd.Timestamp("2025-04-01") + pd.Timedelta(days=int(rng.integers(0, 180))),
                            days=int(rng.integers(70, 150)), seed=int(rng.integers(1 << 30))))
    return out


def inject(obs, struct, ep):
    """Modify the pair's observations on and after ep['T']."""
    rng = np.random.default_rng(ep["seed"])
    k = ep["pair"]
    m = (obs["location_id"] == k[0]) & (obs["date"] >= ep["T"])
    if ep["kind"] == "rebound":                      # a temporary drop that ends after `days`
        m &= obs["date"] < ep["T"] + pd.Timedelta(days=ep["days"])
    if ep["factor"] == 1.0 or not m.any():
        return obs
    y = obs.loc[m, "y"].to_numpy()
    if ep["factor"] < 1:
        pos = np.clip(y, 0, None).astype(int)                  # returns (negative entries) stay as they are
        y2 = np.where(y > 0, rng.binomial(pos, ep["factor"]), y).astype(float)
    else:
        s = struct.loc[(k[0], k[1])].reindex(obs.loc[m, "date"]).to_numpy()
        y2 = y + rng.poisson((ep["factor"] - 1) * s)
    obs = obs.copy()
    obs.loc[m, "y"] = y2
    return obs


def run_variant(name):
    ds = D.load()
    panel = D.observed_panel(ds)
    truth = D.load_ground_truth()
    obs_all = D.uncensored_observations(panel)
    struct = truth.set_index(["location_id", "medicine_id", "date"])["expected_demand_structural"].sort_index()
    model = DemandForecaster(pooling_strength=0.0, **VARIANTS[name])
    rows = []
    for e, ep in enumerate(episodes(ds)):
        loc, med = ep["pair"]
        obs = obs_all[obs_all["medicine_id"] == med]
        obs = inject(obs, struct, ep)
        T0 = ep["T"] + pd.Timedelta(days=ep["days"]) if ep["kind"] == "rebound" else ep["T"]   # the change being scored
        for off in OFFSETS:
            o = T0 - pd.Timedelta(days=1) + pd.Timedelta(days=off)
            hz = pd.date_range(o + pd.Timedelta(days=1), periods=30, freq="D")
            fc, _ = model.forecast_medicine(obs[obs["date"] <= o], sorted(obs["location_id"].unique()), o, hz)
            f = np.asarray(fc[loc], float)
            s = struct.loc[(loc, med)].reindex(hz).to_numpy()
            inside = (hz >= ep["T"]) & ((hz < ep["T"] + pd.Timedelta(days=ep["days"])) if ep["kind"] == "rebound" else True)
            s = s * np.where(inside, ep["factor"], 1.0)
            L = int(ds.combos.loc[(loc, med), "lead_time_days"])
            rows.append(dict(variant=name, ep=e, kind=ep["kind"], factor=ep["factor"], offset=off,
                             ae=np.abs(f - s).sum(), bias=(f - s).sum(), truth=s.sum(),
                             lt_bias=f[:L].sum() - s[:L].sum(), lt_truth=s[:L].sum()))
    return pd.DataFrame(rows)


def summarize(df):
    g = df.groupby(["variant", "kind", "offset"])
    t = pd.DataFrame({"abs_err_pct": g["ae"].sum() / g["truth"].sum() * 100,
                      "bias_pct": g["bias"].sum() / g["truth"].sum() * 100,
                      "lt_bias_pct": g["lt_bias"].sum() / g["lt_truth"].sum() * 100})
    return t


if __name__ == "__main__":
    names = sys.argv[1:] or list(VARIANTS)
    with ProcessPoolExecutor(min(3, len(names))) as ex:
        df = pd.concat(list(ex.map(run_variant, names)), ignore_index=True)
    df.to_csv(OUT / "level_change_bench_rows.csv", index=False, lineterminator="\n")
    t = summarize(df)
    t.round(1).to_csv(OUT / "level_change_bench.csv", lineterminator="\n")
    for kind in ("drop", "rise", "rebound", "none"):
        print(f"\n=== {kind}: absolute error % of true 30-day demand / signed bias %")
        a = t.xs(kind, level="kind")
        print(a["abs_err_pct"].unstack("offset").round(1).to_string())
        print(a["bias_pct"].unstack("offset").round(1).to_string())
