"""Summarise the inventory simulation: per-arm outcomes and paired differences.

Usage: analyze_simulation.py [BASE_ARM [SCENARIO]]
Reads outputs/simulation/[SCENARIO/]daily_<arm>.csv (written by `python -m pharmacy_inventory.simulate`),
writes outputs/simulation/summary.csv, differences.csv and prints the tables.
Differences are paired over site-medicine pairs (same demand, delays and shelf lives
in every arm) with a bootstrap over pairs for the 95% interval.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pharmacy_inventory import config, data as D, simulate as S

SCENARIO = sys.argv[2] if len(sys.argv) > 2 else "none"   # short-dated supply scenario folder
OUT = S.output_dir(SCENARIO)
BASE = sys.argv[1] if len(sys.argv) > 1 else "legacy"     # arm the others are compared with
SUFFIX = "" if BASE == "legacy" else f"_vs_{BASE}"
HOLD_RATE = 0.20          # ASSUMPTION for the illustrative cost: annual holding cost, share of stock value
LOST_MULT = (1.0, 5.0)    # ASSUMPTION: lost sale costs this multiple of the unit cost
B = 4000


def load():
    ds = D.load()
    m = {}
    for p in sorted(OUT.glob("daily_*.csv")):
        name = p.stem[len("daily_"):]
        m[name] = S.per_combo_metrics(pd.read_csv(p, parse_dates=["date"]), ds).set_index(["location_id", "medicine_id"])
    return ds, m


def totals(m, idx=None):
    x = m if idx is None else m.iloc[idx]
    return dict(fill=x["sold"].sum() / x["demand"].sum() * 100,
                stockout=x["stockout_days"].sum() / x["days"].sum() * 100,
                waste=x["waste_value"].sum(), lost=x["lost_value"].sum(),
                inventory=x["avg_inventory_value"].sum())


def main():
    ds, arms = load()
    days = next(iter(arms.values()))["days"].iloc[0]
    rows = []
    for n, m in arms.items():
        t = totals(m)
        top = arms["legacy"]["lost_value"].idxmax()      # the single costliest pair under the legacy rule
        t.update(arm=n, orders=int(m["orders"].sum()), pairs=len(m),
                 stockout_days=int(m["stockout_days"].sum()), pairs_ever_out=int((m["stockout_days"] > 0).sum()),
                 lost_excl_top_pair=m["lost_value"].drop(top).sum())
        for k in LOST_MULT:
            t[f"cost_lost{int(k)}x"] = t["waste"] + k * t["lost"] + HOLD_RATE * t["inventory"] * days / 365
        rows.append(t)
    s = pd.DataFrame(rows).set_index("arm")
    s.round(2).to_csv(OUT / "summary.csv", lineterminator="\n")
    print(f"(single costliest pair under the legacy rule, excluded in lost_excl_top_pair: {top})")
    print(s.round(1).to_string())

    rng = np.random.default_rng(7)
    ref = arms[BASE]
    n = len(ref)
    boots = rng.integers(0, n, (B, n))
    diffs = []
    for name, m in arms.items():
        if name == BASE:
            continue
        m = m.reindex(ref.index)
        d0 = {k: totals(m)[k] - totals(ref)[k] for k in ("fill", "stockout", "waste", "lost", "inventory")}
        bs = {k: [] for k in d0}
        for ix in boots:
            a, b = totals(m, ix), totals(ref, ix)
            for k in d0:
                bs[k].append(a[k] - b[k])
        for k in d0:
            lo, hi = np.percentile(bs[k], [2.5, 97.5])
            diffs.append(dict(arm=name, metric=k, diff=d0[k], lo=lo, hi=hi))
    d = pd.DataFrame(diffs)
    d.round(2).to_csv(OUT / f"differences{SUFFIX}.csv", index=False, lineterminator="\n")
    print("\nDifference vs", BASE, "(arm minus legacy; fill and stockout in points, others in USD)")
    print(d.pivot(index="arm", columns="metric", values="diff").round(1).to_string())
    print("\n95% intervals")
    for _, r in d.iterrows():
        print(f"{r.arm:20s} {r.metric:10s} {r['diff']:10.1f}  [{r.lo:10.1f}, {r.hi:10.1f}]")


if __name__ == "__main__":
    main()
