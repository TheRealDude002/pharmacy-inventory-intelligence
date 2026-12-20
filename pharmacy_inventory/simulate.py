"""Inventory simulator: run ordering policies through the same simulated pharmacy.

Why
---
Forecast accuracy is a proxy. What a pharmacy cares about is whether medicine
is on the shelf when needed (fill rate, stock-out days), how much expires
unused (waste), and how much capital sits in stock. This module measures those
by replaying the 81 site-medicine pairs day by day.

World
-----
* Demand each day is the generator's realised demand (``true_demand``), the
  demand that would have been dispensed with unlimited stock. Every arm faces
  exactly the same demand, the same supplier delays and the same shelf lives
  (common random numbers), so differences between arms come from the policy.
* Pairs with under ``MIN_HISTORY_DAYS`` of history at ``SIM_START`` are left out (three pairs
  introduced in 2025, leaving 78 of 81); how to stock a brand-new item is a separate question.
* Start state: the batches actually on the shelf at the end of the day before
  ``SIM_START``, plus orders already in transit (real receipts that arrive
  within one lead time). Both arms therefore start identically.
* Each day: arrivals are received; batches whose expiry date has been reached
  are written off; demand is served first-expiry-first-out; unmet demand is a
  lost sale. At the end of the day the policy may place an order. It arrives
  after the lead time, late by 1-4 days with probability ``SIM_DELAY_PROB``,
  with a shelf life drawn from the combo's observed receipts.
* Forecasts are refitted every ``SIM_REFIT_EVERY_DAYS`` days on the history
  *the arm itself produced*: simulated sales are appended to the real history
  before ``SIM_START``, and a day that ends with zero stock counts as censored,
  exactly as in the real data. A policy that stocks out therefore degrades its
  own future forecasts.
* Safety-stock dispersion is fitted on 2024 origins only (see ``evaluate.py``).

An arm is a (forecaster, policy) pair, see ``ARMS``. Nothing here reads data
the arm could not have had at the time, except the generator's demand path that
defines the world.
"""
import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as B
from . import config
from . import data as D
from . import expiry as X
from . import policy as P

WARMUP_DAYS = 28            # excluded from metrics: longest lead time plus a refit cycle
HORIZON = 40                # forecast days per refit (30-day horizon plus the refit gap)


@dataclass(frozen=True)
class Arm:
    forecaster: str         # glm | glm_v1 | glm_fast | legacy | weekday56 | flat28 | oracle
    policy: str             # new | new_no_expiry | legacy
    service_level: float = config.SERVICE_LEVEL


ARMS = {
    "legacy":            Arm("legacy", "legacy"),       # the original pipeline, as operated
    "glm_legacy_rule":   Arm("glm", "legacy"),          # new forecast, old ordering rule
    "legacy_fc_new":     Arm("legacy", "new"),          # old forecast, new ordering rule
    "glm_new":           Arm("glm", "new"),             # the full new system
    "glm_v1_new":        Arm("glm_v1", "new"),          # first published model with the new policy
    "glm_fast_new":      Arm("glm_fast", "new"),        # full system with fast level-change detection
    "glm_new_90":        Arm("glm", "new", 0.90),
    "glm_new_99":        Arm("glm", "new", 0.99),
    "glm_new_no_expiry": Arm("glm", "new_no_expiry"),   # order-up-to without expiry awareness
    "weekday56_new":     Arm("weekday56", "new"),
    "flat28_new":        Arm("flat28", "new"),
    "oracle_new":        Arm("oracle", "new"),          # true structural demand (upper bound)
}


# ---------------------------------------------------------------------------
# One site-medicine pair
# ---------------------------------------------------------------------------
class Combo:
    """Shelf state of one site-medicine pair. Batches are [expiry, quantity]."""

    def __init__(self, key, lead, pack, dating_plan, unit_cost, category, batches, pipeline):
        self.key, self.lead, self.pack = key, int(lead), int(pack)
        self.dating_plan, self.unit_cost, self.category = int(dating_plan), float(unit_cost), category
        self.batches = sorted([list(b) for b in batches], key=lambda b: b[0])
        self.pipeline = list(pipeline)          # (arrival_date, quantity, expiry_date)
        self.recent = []                        # sold units per day, last 90 (for the legacy rule)

    def on_hand(self):
        return float(sum(q for _, q in self.batches))

    def on_order(self):
        return float(sum(q for _, q, _ in self.pipeline))

    def step(self, day, demand):
        """Receive, expire, serve. Returns (received, wasted, sold, lost)."""
        received = 0.0
        due = [p for p in self.pipeline if p[0] <= day]
        if due:
            self.pipeline = [p for p in self.pipeline if p[0] > day]
            for _, q, exp in due:
                self.batches.append([exp, float(q)])
                received += float(q)
            self.batches.sort(key=lambda b: b[0])
        wasted = sum(q for e, q in self.batches if e <= day)
        self.batches = [b for b in self.batches if b[0] > day]
        need = float(demand)
        sold = 0.0
        for b in self.batches:                  # FEFO: list is sorted by expiry
            take = min(b[1], need)
            b[1] -= take
            need -= take
            sold += take
            if need <= 0:
                break
        self.batches = [b for b in self.batches if b[1] > 1e-9]
        return received, float(wasted), sold, float(demand) - sold

    def batch_frame(self):
        return pd.DataFrame({"batch_id": np.arange(len(self.batches)),
                             "expiry_date": [b[0] for b in self.batches],
                             "quantity_on_hand": [b[1] for b in self.batches]})


# ---------------------------------------------------------------------------
# Forecast sources, refitted on the simulated history
# ---------------------------------------------------------------------------
def _forecast_source(kind, ds, truth):
    if kind == "glm":           # the earlier configuration: no fast level-change test
        from .forecast import DemandForecaster
        model = DemandForecaster(tail_z=0.0)
        return lambda panel, o, hz: B.new_forecaster(ds, panel, model)(o, hz)
    if kind == "glm_v1":        # the first published model: no category pooling, no fast level-change test
        from .forecast import DemandForecaster
        model = DemandForecaster(pooling_strength=0.0, tail_z=0.0)
        return lambda panel, o, hz: B.new_forecaster(ds, panel, model)(o, hz)
    if kind == "glm_fast":      # current default: fast level-change test (drops, and recoveries after drops)
        return lambda panel, o, hz: B.new_forecaster(ds, panel)(o, hz)
    if kind == "weekday56":
        return lambda panel, o, hz: B.weekday_profile_forecaster(panel)(o, hz)
    if kind == "flat28":
        return lambda panel, o, hz: B.flat_forecaster(panel)(o, hz)
    if kind == "oracle":
        fc = B.oracle_forecaster(truth, "expected_demand_structural")

        def src(panel, o, hz):                   # the truth ends with the data: hold the last value
            return {k: pd.Series(v).ffill().bfill().to_numpy(float) for k, v in fc(o, hz).items()}
        return src
    if kind == "legacy":
        from .legacy import pharma_lib as L

        def src(panel, o, hz):
            out = {}
            for k, g in panel.loc[panel["date"] <= o].groupby(["location_id", "medicine_id"]):
                s = g.set_index("date")["dispensed"].sort_index()
                f, _ = L.forecast_combo(s, o, list(hz))
                if f is not None:
                    out[k] = np.array([f[d] for d in hz], float)
            return out
        return src
    raise ValueError(kind)


def dispersion_by_category():
    path = config.EVALUATION_DIR / "calibration_dispersion.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m pharmacy_inventory.evaluate` first")
    t = pd.read_csv(path).set_index("group")["dispersion_c"]
    return t.to_dict()


# ---------------------------------------------------------------------------
# Short-dated supply scenarios
# ---------------------------------------------------------------------------
# name -> (share of orders short-dated, shortest, longest remaining shelf life in days).
# A short-dated order gets the smaller of its normal shelf life and a draw from [lo, hi],
# so a lot that is already short is never lengthened. Applies to orders placed during the
# run only (starting stock and in-transit orders are left alone).
SCENARIOS = {
    "none": None,
    "short_mix10": (0.10, 60, 120),
    "short_mix25": (0.25, 60, 120),     # headline
    "short_mix50": (0.50, 60, 120),
    "short_cap60": (1.00, 60, 60),      # severe stress: every order capped at 60 days
}


# Demand-collapse scenarios: name -> (share of pairs hit, level their demand falls to, as a
# fraction of normal). From config.SIM_COLLAPSE_START the hit pairs keep that level for the rest
# of the run. Which pairs are hit depends only on the seed, so every arm faces the same collapse.
COLLAPSES = {
    "collapse_80": (0.20, 0.20),    # headline: demand falls 80%
    "collapse_50": (0.20, 0.50),
}
ALL_SCENARIOS = list(SCENARIOS) + list(COLLAPSES)


def collapse_demand(dem: dict, days: pd.DatetimeIndex, name: str, seed: int) -> dict:
    """Demand paths after a collapse scenario (copies; the input is not modified).
    Other scenario names return the paths unchanged."""
    if name not in COLLAPSES:
        return dem
    share, level = COLLAPSES[name]
    keys = sorted(dem)
    hit = np.random.default_rng([seed, 11]).choice(len(keys), int(round(share * len(keys))), replace=False)
    hit = {keys[i] for i in hit}
    after = np.asarray(days >= config.SIM_COLLAPSE_START)
    out = {}
    for k, v in dem.items():
        v = np.array(v, float)
        if k in hit:
            v[after] = np.floor(v[after] * level + 0.5)      # whole units, halves round up
        out[k] = v
    return out


def apply_scenario(dating: np.ndarray, name: str, rng: np.random.Generator) -> np.ndarray:
    """Shelf life (days) of each potential order after the scenario. ``none`` draws nothing."""
    if name in COLLAPSES:           # demand scenarios do not touch shelf lives
        return dating
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {list(SCENARIOS) + list(COLLAPSES)}")
    spec = SCENARIOS[name]
    if spec is None:
        return dating
    share, lo, hi = spec
    short = rng.random(len(dating)) < share
    replacement = rng.integers(lo, hi + 1, len(dating))
    return np.where(short, np.minimum(dating, replacement), dating)


# ---------------------------------------------------------------------------
# The simulation
# ---------------------------------------------------------------------------
def _build_world(ds, seed, scenario="none"):
    start = config.SIM_START
    ab = D.active_batches(ds, start - pd.Timedelta(days=1))
    days = pd.date_range(start, config.SIM_END, freq="D")
    combos, draws = {}, {}
    for i, (key, row) in enumerate(ds.combos.iterrows()):
        loc, med = key
        if (start - row["first_date"]).days < config.MIN_HISTORY_DAYS:
            continue            # introduced too late to have a forecastable history (a cold-start case)
        init = ab[(ab["location_id"] == loc) & (ab["medicine_id"] == med)]
        lead = int(row["lead_time_days"])
        b = ds.batches[(ds.batches["location_id"] == loc) & (ds.batches["medicine_id"] == med)]
        transit = b[(b["arrival_date"] >= start) & (b["arrival_date"] < start + pd.Timedelta(days=lead))]
        combos[key] = dict(lead=lead, pack=row["pack_size"], dating_plan=row["planning_dating_days"],
                           unit_cost=row["unit_cost"], category=row["therapeutic_category"],
                           batches=list(zip(init["expiry_date"], init["quantity_on_hand"].astype(float))),
                           pipeline=list(zip(transit["arrival_date"], transit["quantity_received"].astype(float),
                                             transit["expiry_date"])))
        rng = np.random.default_rng(seed + i)
        dating = (b["expiry_date"] - b["arrival_date"]).dt.days.to_numpy()
        late = rng.random(len(days)) < config.SIM_DELAY_PROB
        delay = np.where(late, rng.integers(1, 5, len(days)), 0)
        lots = rng.choice(dating, len(days))
        # own random stream: the default draws above are unchanged, and every arm gets the same lots
        lots = apply_scenario(lots, scenario, np.random.default_rng([seed, i, 7]))
        draws[key] = dict(delay=delay, dating=lots)
    return days, combos, draws


def simulate(ds, truth, panel, arm: Arm, seed=None, log=None, scenario="none"):
    """Run one arm. Returns one row per combo-day: demand, sold, lost, waste, received,
    end-of-day stock and the quantity ordered that day."""
    seed = config.SIM_SEED if seed is None else seed
    days, specs, draws = _build_world(ds, seed, scenario)
    state = {k: Combo(k, **s) for k, s in specs.items()}
    c_by_cat = dispersion_by_category()
    source = _forecast_source(arm.forecaster, ds, truth)
    demand = truth.set_index(["location_id", "medicine_id", "date"])["true_demand"].sort_index()
    dem = {k: demand.loc[k].reindex(days).to_numpy(float) for k in state}
    dem = collapse_demand(dem, days, scenario, seed)
    hist = panel.loc[panel["date"] < config.SIM_START]
    for k, cb in state.items():
        cb.recent = list(hist.loc[(hist["location_id"] == k[0]) & (hist["medicine_id"] == k[1]),
                                  "dispensed"].to_numpy(float)[-90:])
    sim_rows, rows = [], []
    refit_every = config.SIM_REFIT_EVERY_DAYS

    def refit(origin):
        p = pd.concat([hist, pd.DataFrame(sim_rows)], ignore_index=True) if sim_rows else hist
        hz = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        return source(p, origin, hz), origin

    fc, fc_origin = refit(config.SIM_START - pd.Timedelta(days=1))
    t0 = time.time()
    for t, day in enumerate(days):
        for key, cb in state.items():
            rec, waste, sold, lost = cb.step(day, dem[key][t])
            cb.recent.append(sold)
            del cb.recent[:-90]
            sim_rows.append(dict(location_id=key[0], medicine_id=key[1], date=day, dispensed=sold,
                                 on_hand_eod=cb.on_hand(), missing=False, censored=cb.on_hand() <= 0))
            rows.append([day, key[0], key[1], dem[key][t], sold, lost, waste, rec, cb.on_hand(), 0.0])
        if t % refit_every == refit_every - 1:
            fc, fc_origin = refit(day)
            if log:
                log(f"{day.date()} refit ({time.time() - t0:.0f}s)")
        off = (day - fc_origin).days
        for i, (key, cb) in enumerate(state.items()):
            f = fc.get(key)
            if f is None:                       # too little history to forecast: hold the recent rate
                f = np.full(HORIZON, float(np.mean(cb.recent[-28:])))
            else:
                f = np.asarray(f, float)[off:]
            q = _decide(arm, cb, day, f, c_by_cat)
            if q > 0:
                arrive = day + pd.Timedelta(days=cb.lead + int(draws[key]["delay"][t]))
                cb.pipeline.append((arrive, float(q), arrive + pd.Timedelta(days=int(draws[key]["dating"][t]))))
                rows[len(rows) - len(state) + i][-1] = float(q)
    cols = ["date", "location_id", "medicine_id", "demand", "sold", "lost", "waste", "received",
            "on_hand", "ordered"]
    return pd.DataFrame(rows, columns=cols)


def _decide(arm, cb, day, f, c_by_cat):
    """Order quantity for one combo at the end of ``day``."""
    c = c_by_cat.get(cb.category, c_by_cat["ALL"])
    if arm.policy == "legacy":
        rate = P.legacy_rate(f[:config.HORIZON_DAYS], np.asarray(cb.recent, float))
        return P.legacy_policy(rate, cb.on_hand(), cb.on_order(), cb.lead, cb.pack).qty
    if arm.policy == "new":
        usable = X.usable_stock(cb.batch_frame(), day, f)
        return P.new_policy(f, usable, cb.on_order(), cb.lead, cb.pack, c, cb.dating_plan,
                            service_level=arm.service_level).qty
    if arm.policy == "new_no_expiry":
        return P.new_policy(f, cb.on_hand(), cb.on_order(), cb.lead, cb.pack, c, 10 ** 5,
                            service_level=arm.service_level).qty
    raise ValueError(arm.policy)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def per_combo_metrics(daily, ds) -> pd.DataFrame:
    """One row per combo, over the evaluation window (after the warm-up)."""
    d = daily[daily["date"] >= config.SIM_START + pd.Timedelta(days=WARMUP_DAYS)].copy()
    cost = ds.combos["unit_cost"]
    d["cost"] = [cost[(a, b)] for a, b in zip(d["location_id"], d["medicine_id"])]
    d["stockout"] = (d["lost"] > 1e-9).astype(float)
    g = d.groupby(["location_id", "medicine_id"])
    m = pd.DataFrame({
        "demand": g["demand"].sum(), "sold": g["sold"].sum(), "lost": g["lost"].sum(),
        "waste": g["waste"].sum(), "stockout_days": g["stockout"].sum(), "days": g["stockout"].size(),
        "orders": g["ordered"].apply(lambda s: (s > 0).sum()),
        "avg_on_hand": g["on_hand"].mean()})
    c = cost.reindex(m.index)
    m["lost_value"] = m["lost"] * c
    m["waste_value"] = m["waste"] * c
    m["avg_inventory_value"] = m["avg_on_hand"] * c
    m["fill_rate"] = m["sold"] / m["demand"]
    return m.reset_index()


def summarize_arm(m: pd.DataFrame) -> dict:
    return dict(
        fill_rate=m["sold"].sum() / m["demand"].sum() * 100,
        fill_rate_mean_combo=m["fill_rate"].mean() * 100,
        stockout_day_rate=m["stockout_days"].sum() / m["days"].sum() * 100,
        waste_value=m["waste_value"].sum(), lost_value=m["lost_value"].sum(),
        avg_inventory_value=m["avg_inventory_value"].sum(), orders=int(m["orders"].sum()))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def output_dir(scenario="none") -> Path:
    """Folder for an arm's daily results: the default folder, or a subfolder per scenario."""
    base = config.OUTPUT_DIR / "simulation"
    return base if scenario == "none" else base / scenario


def _run_arm(job):
    name, scenario = job
    ds = D.load()
    panel = D.observed_panel(ds)
    truth = D.load_ground_truth()
    t0 = time.time()
    daily = simulate(ds, truth, panel, ARMS[name], scenario=scenario,
                     log=lambda s: print(f"[{name}] {s}", flush=True))
    out = output_dir(scenario)
    out.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out / f"daily_{name}.csv", index=False, lineterminator="\n")
    print(f"[{name}] done in {time.time() - t0:.0f}s", flush=True)
    return name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--scenario", default="none", choices=ALL_SCENARIOS,
                    help="stress scenario (short-dated supply or demand collapse); results go to outputs/simulation/<scenario>/")
    a = ap.parse_args(argv)
    jobs = [(n, a.scenario) for n in a.arms]
    if a.jobs > 1 and len(a.arms) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.jobs) as ex:
            for n in ex.map(_run_arm, jobs):
                print("finished", n, flush=True)
    else:
        for j in jobs:
            _run_arm(j)


if __name__ == "__main__":
    main()
