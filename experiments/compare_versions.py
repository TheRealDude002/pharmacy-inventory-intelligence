"""Paired comparison of model versions on the 25-origin backtest.

Reads outputs/assessment/run_level_detection_rows.pkl (rows for v1, base = v2, final = v3,
written by run_level_detection.py v1 base final). v1 = first published model, v2 = v1 +
category pooling, v3 = v2 + fast level-change detection (the current default).
"""
import numpy as np
import pandas as pd

from pharmacy_inventory import config

r = pd.read_pickle(config.OUTPUT_DIR / "assessment" / "run_level_detection_rows.pkl")
key = ["origin", "location_id", "medicine_id"]
M = {n: r[r.model == k].set_index(key).sort_index() for n, k in (("v1", "v1"), ("v2", "base"), ("v3", "final"))}
idx = M["v1"].index
DROP = {("LOC02", "MED002"), ("LOC03", "MED007"), ("LOC03", "MED003"), ("LOC01", "MED022")}
pair = pd.Series([(a, b) for _, a, b in idx], index=idx)
is_drop = pair.isin(DROP)
per = pd.Series(["development" if o < config.SELECTION_CUTOFF else "holdout" for o, _, _ in idx], index=idx)
rng = np.random.default_rng(3)
origins = sorted(set(o for o, _, _ in idx))
oi = pd.Series([o for o, _, _ in idx], index=idx)


def wape(name, mask=None):
    m = M[name]
    mask = np.ones(len(m), bool) if mask is None else np.asarray(mask)
    return m["ae_s"].to_numpy()[mask].sum() / m["s"].to_numpy()[mask].sum() * 100


def boot_diff(a, b, mask=None, n=3000):
    """WAPE(b) - WAPE(a), bootstrap over origins."""
    mask = np.ones(len(idx), bool) if mask is None else np.asarray(mask)
    A = M[a][["ae_s", "s"]].to_numpy(); Bm = M[b][["ae_s", "s"]].to_numpy()
    oid = oi.to_numpy()
    present = [o for o in origins if ((oid == o) & mask).any()]       # resample only origins in the slice
    sums = {o: ((A[(oid == o) & mask].sum(0)), (Bm[(oid == o) & mask].sum(0))) for o in present}
    out = []
    for _ in range(n):
        pick = rng.choice(len(present), len(present))
        sa = sum(sums[present[i]][0] for i in pick); sb = sum(sums[present[i]][1] for i in pick)
        out.append(sb[0] / sb[1] * 100 - sa[0] / sa[1] * 100)
    d = wape(b, mask) - wape(a, mask)
    return d, np.percentile(out, 2.5), np.percentile(out, 97.5)


rows = []
for label, mask in (("all", None), ("development", per == "development"), ("holdout", per == "holdout"),
                    ("drop-episode pairs", is_drop), ("other pairs", ~is_drop)):
    mk = None if mask is None else mask.to_numpy()
    for a, b in (("v1", "v2"), ("v2", "v3"), ("v1", "v3")):
        d, lo, hi = boot_diff(a, b, mk)
        rows.append(dict(slice=label, step=f"{a} to {b}", before=wape(a, mk), after=wape(b, mk), diff=d, lo=lo, hi=hi))
t = pd.DataFrame(rows).round(2)
print(t.to_string(index=False))
t.to_csv(config.OUTPUT_DIR / "assessment" / "compare_versions.csv", index=False, lineterminator="\n")

d13 = (M["v3"]["ae_s"] - M["v1"]["ae_s"]).to_numpy()
tot = M["v1"]["ae_s"].sum()
ch = np.abs(d13) > 1e-6
print(f"\nv1 to v3: {ch.sum()} of {len(d13)} forecasts changed; better {(d13 < -1e-6).sum()}, worse {(d13 > 1e-6).sum()}")
print(f"net change in absolute error: {d13.sum() / tot * 100:+.1f}%; gains {d13[d13 < 0].sum() / tot * 100:+.1f}%, losses {d13[d13 > 0].sum() / tot * 100:+.1f}%")
cat = M["v1"]["therapeutic_category"]
c = pd.DataFrame({"v1": M["v1"]["ae_s"].groupby(cat).sum() / M["v1"]["s"].groupby(cat).sum() * 100,
                  "v3": M["v3"]["ae_s"].groupby(cat).sum() / M["v3"]["s"].groupby(cat).sum() * 100}).round(2)
c["diff"] = (c.v3 - c.v1).round(2)
print("\nby category\n", c.to_string())
x = pd.DataFrame({"d": d13, "s": M["v1"]["s"].to_numpy()}, index=idx).reset_index()
x["pair"] = x.location_id + " " + x.medicine_id
print("\nlargest regressions (extra abs error as % of that forecast's demand)")
w = x.sort_values("d", ascending=False).head(5)
print(w.assign(pct=(w.d / w.s * 100).round(1))[["origin", "pair", "pct"]].to_string(index=False))
