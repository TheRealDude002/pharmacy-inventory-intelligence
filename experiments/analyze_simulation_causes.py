"""Which pairs and which circumstances produce the simulated lost sales?"""
import numpy as np
import pandas as pd

from pharmacy_inventory import config, data as D, simulate as S

OUT = config.OUTPUT_DIR / "simulation"
ds, truth = D.load(), D.load_ground_truth()
cost = ds.combos["unit_cost"]
tr = truth.sort_values("date").copy()
g = tr.groupby(["location_id", "medicine_id"])
# did the pair have an outbreak/spike in the previous 30 days, or a change of drop level in the previous 45 days?
tr["shock"] = ((tr["outbreak_factor"] > 1) | (tr["spike_factor"] > 1)).astype(float)
tr["shock_30d"] = g["shock"].transform(lambda s: s.rolling(30, min_periods=1).max())
tr["drop_chg_45d"] = g["drop_factor"].transform(lambda s: s.diff().abs().gt(0.05).astype(float).rolling(45, min_periods=1).max())
tr = tr.set_index(["location_id", "medicine_id", "date"])
warm = config.SIM_START + pd.Timedelta(days=S.WARMUP_DAYS)
for arm in ("glm_new", "flat28_new", "legacy"):
    d = pd.read_csv(OUT / f"daily_{arm}.csv", parse_dates=["date"])
    d = d[d["date"] >= warm].join(tr[["shock_30d", "drop_chg_45d"]], on=["location_id", "medicine_id", "date"])
    d["v"] = d["lost"] * [cost[(a, b)] for a, b in zip(d["location_id"], d["medicine_id"])]
    tot = d["v"].sum()
    print(f"\n=== {arm}  lost value {tot:,.0f}")
    print("  within 30d of an outbreak/spike: {:.0f}% of lost value, on {:.0f}% of days".format(
        100 * d.loc[d["shock_30d"] > 0, "v"].sum() / tot, 100 * (d["shock_30d"] > 0).mean()))
    print("  within 45d of a demand level change: {:.0f}% of lost value, on {:.0f}% of days".format(
        100 * d.loc[d["drop_chg_45d"] > 0, "v"].sum() / tot, 100 * (d["drop_chg_45d"] > 0).mean()))
    by = d.groupby(["location_id", "medicine_id"])["v"].sum().sort_values(ascending=False)
    print("  top 5 pairs hold {:.0f}% of lost value; top 10: {:.0f}%".format(
        100 * by.head(5).sum() / tot, 100 * by.head(10).sum() / tot))
    nm = ds.combos["medicine_name"]
    for k, v in by.head(5).items():
        print(f"    {k[0]} {k[1]} {nm[k]:35s} {v:9,.0f}  (unit cost {cost[k]:.2f})")
    ev = d[d["lost"] > 0].groupby(["location_id", "medicine_id"]).size()
    print(f"  pairs with any stock-out day: {len(ev)} of {d.groupby(['location_id','medicine_id']).ngroups}; stock-out days: {int(ev.sum())}")
