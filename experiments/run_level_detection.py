"""Full 25-origin backtest of level-change detection variants (GLM forecaster).

    python experiments/run_level_detection.py            # all variants
    python experiments/run_level_detection.py base up14  # chosen variants
Writes outputs/assessment/run_level_detection.csv and prints a table.
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pharmacy_inventory import backtest as B, config, data as D
from pharmacy_inventory.forecast import DemandForecaster

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = config.OUTPUT_DIR / "assessment"
OUT.mkdir(parents=True, exist_ok=True)
DROP_PAIRS = {("LOC02", "MED002"), ("LOC03", "MED007"), ("LOC03", "MED003"), ("LOC01", "MED022")}
VARIANTS = {
    "v1":          dict(pooling_strength=0.0, tail_z=0.0),         # the first published model
    "fast_nopool": dict(pooling_strength=0.0),                    # v1 + fast level-change test, no pooling
    "fast_pool2500": dict(pooling_strength=2500.0),
    "fast_pool1000": dict(pooling_strength=1000.0),
    "fast_pool5000": dict(pooling_strength=5000.0),
    "base":        dict(tail_z=0.0),                               # tail test off (the earlier default)
    "dropsOnly":   dict(tail_z=3.5, tail_min_days_up=999, tail_rebound_fast=False),
    "dropsRebound": dict(tail_z=3.5, tail_min_days_up=999, tail_rebound_fast=True),
    "dropsRebound_mc3": dict(tail_z=3.5, tail_min_days_up=999, tail_rebound_fast=True, tail_min_change=0.3),
    "dropsRebound_z4": dict(tail_z=4.0, tail_min_days_up=999, tail_rebound_fast=True),
    "reb_up42":    dict(tail_z=3.5, tail_min_days_up=42, tail_rebound_fast=True),
    "final":       dict(),                                          # current default
    "sustained":   dict(tail_min_days_up=28, tail_rise_sustained=True),
    "sustained35": dict(tail_min_days_up=35, tail_rise_sustained=True),
}


def run(name):
    ds = D.load()
    panel = D.observed_panel(ds)
    truth = D.load_ground_truth()
    r = B.run(B.new_forecaster(ds, panel, DemandForecaster(**VARIANTS[name])), ds, panel,
              config.BACKTEST_ORIGINS, truth=truth, label=name)
    return r


def table(rows):
    out = []
    for name, r in rows.groupby("model"):
        per = B.period_of(r["origin"])
        key = list(zip(r["location_id"], r["medicine_id"]))
        drop = np.array([k in DROP_PAIRS for k in key])
        rest = r[~drop]
        s = B.summarize(r)
        out.append(dict(variant=name, WAPE=s["WAPE_structural"], bias=s["Bias_structural"], LT_err=s["LT_err_true"],
                        Month_err=s["Month_err_true"],
                        dev=B.summarize(r[per == "development (Jan-Aug)"])["WAPE_structural"],
                        holdout=B.summarize(r[per == "holdout (Sep-Dec)"])["WAPE_structural"],
                        drop_pairs=B.summarize(r[drop])["WAPE_structural"],
                        other_pairs=B.summarize(rest)["WAPE_structural"],
                        other_bias=B.summarize(rest)["Bias_structural"]))
    return pd.DataFrame(out).set_index("variant").round(2)


if __name__ == "__main__":
    names = sys.argv[1:] or list(VARIANTS)
    with ProcessPoolExecutor(3) as ex:
        rows = pd.concat(list(ex.map(run, names)), ignore_index=True)
    rows.to_pickle(OUT / "run_level_detection_rows.pkl")
    t = table(rows)
    t.to_csv(OUT / "run_level_detection.csv", lineterminator="\n")
    print(t.to_string())
