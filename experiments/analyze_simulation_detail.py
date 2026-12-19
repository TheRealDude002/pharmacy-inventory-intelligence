"""Where do the simulated lost sales and waste come from?

Splits lost sales by whether the demand day was inside an outbreak or spike (generator
ground truth, used for attribution only), and shows when waste happens.
"""
import numpy as np
import pandas as pd

from pharmacy_inventory import config, data as D, simulate as S

OUT = config.OUTPUT_DIR / "simulation"
ds, truth = D.load(), D.load_ground_truth()
cost = ds.combos["unit_cost"]
t = truth.set_index(["location_id", "medicine_id", "date"])
shock = ((t["outbreak_factor"] > 1.0) | (t["spike_factor"] > 1.0)).rename("shock")
warm = config.SIM_START + pd.Timedelta(days=S.WARMUP_DAYS)
rows, waste_t = [], {}
for p in sorted(OUT.glob("daily_*.csv")):
    n = p.stem[6:]
    d = pd.read_csv(p, parse_dates=["date"])
    d = d[d["date"] >= warm].join(shock, on=["location_id", "medicine_id", "date"])
    d["c"] = [cost[(a, b)] for a, b in zip(d["location_id"], d["medicine_id"])]
    d["lost_v"] = d["lost"] * d["c"]
    rows.append(dict(arm=n, lost_total=d["lost_v"].sum(),
                     lost_on_shock_days=d.loc[d["shock"], "lost_v"].sum(),
                     lost_on_normal_days=d.loc[~d["shock"], "lost_v"].sum(),
                     shock_day_share=d["shock"].mean() * 100,
                     demand_value_on_shock_days_pct=(d.loc[d["shock"], "demand"] * d.loc[d["shock"], "c"]).sum()
                     / (d["demand"] * d["c"]).sum() * 100))
    w = d[d["waste"] > 0]
    waste_t[n] = (w["waste"] * w["c"]).groupby(w["date"].dt.to_period("M")).sum()
r = pd.DataFrame(rows).set_index("arm").round(1)
print(r.to_string())
print("\nWaste value by month, per arm (USD)")
print(pd.DataFrame(waste_t).fillna(0).round(0).to_string())
r.to_csv(OUT / "lost_sales_by_shock.csv", lineterminator="\n")
