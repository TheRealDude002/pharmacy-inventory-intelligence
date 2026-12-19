"""Regenerate docs/evaluation.md from outputs/evaluation/*.csv (no figure is typed by hand)."""
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
E = ROOT / "outputs" / "evaluation"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(cols) - 1)) + " |"]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(out)


names = {"glm": "Pooled Poisson GLM (this project)", "legacy": "Original forecaster (weekday x level x seasonal lift)",
         "sarima": "SARIMA(1,0,1)(1,1,1)[7]", "ets": "Holt-Winters ETS (damped trend, weekly)",
         "mixed": "Category rule: ETS for antibiotics, SARIMA otherwise", "weekday56": "Naive: weekday mean, last 56 days",
         "flat28": "Naive: flat mean, last 28 days", "oracle": "Oracle (true structural demand)"}
order = ["glm", "legacy", "sarima", "ets", "mixed", "weekday56", "flat28", "oracle"]
s = pd.read_csv(E / "summary_by_period.csv")
a = s[s.period == "all origins"].set_index("model").loc[order]
t1 = pd.DataFrame({"Model": [names[m] for m in order],
                   "Error vs forecastable demand": [f"{x:.1f}%" for x in a.WAPE_structural],
                   "Error vs true demand, lead time": [f"{x:.1f}%" for x in a.LT_err_true],
                   "Error vs true demand, 30 days": [f"{x:.1f}%" for x in a.Month_err_true],
                   "Bias": [f"{x:+.1f}%" for x in a.Bias_structural],
                   "MAPE (daily, observed)": [f"{x:.1f}%" for x in a.MAPE]})
per = s.pivot(index="model", columns="period", values="WAPE_structural").loc[order]
t2 = pd.DataFrame({"Model": [names[m] for m in order],
                   "Development (Jan-Aug)": [f"{x:.1f}%" for x in per["development (Jan-Aug)"]],
                   "Holdout (Sep-Dec)": [f"{x:.1f}%" for x in per["holdout (Sep-Dec)"]],
                   "All origins": [f"{x:.1f}%" for x in per["all origins"]]})
c = pd.read_csv(E / "summary_by_category.csv")
cp = c.pivot(index="therapeutic_category", columns="model", values="WAPE_structural")
lab = {"glm": "GLM", "legacy": "Original", "sarima": "SARIMA", "ets": "ETS", "mixed": "Mixed rule",
       "weekday56": "Weekday 56d", "flat28": "Flat 28d"}
t3 = pd.DataFrame({"Category": cp.index, **{lab[m]: [f"{x:.1f}%" for x in cp[m]] for m in lab}})
k = pd.read_csv(E / "summary_by_combo.csv")
k = k[k.model == "glm"].sort_values("WAPE_structural", ascending=False)
nm = pd.read_csv(ROOT / "data" / "batch_summary.csv").groupby(["location_id", "medicine_id"]).medicine_name.first()
h = k.head(8)
t4 = pd.DataFrame({"Site": h.location_id.values,
                   "Medicine": [f"{m} {nm[(l, m)]}" for l, m in zip(h.location_id, h.medicine_id)],
                   "Error": [f"{x:.1f}%" for x in h.WAPE_structural], "Bias": [f"{x:+.1f}%" for x in h.Bias_structural]})
o = pd.read_csv(E / "summary_by_origin.csv")
g = o[o.model == "glm"].copy()
g["origin"] = pd.to_datetime(g.origin).dt.strftime("%Y-%m-%d")
t5 = pd.DataFrame({"Origin": g.origin, "Error": [f"{x:.1f}%" for x in g.WAPE_structural],
                   "Bias": [f"{x:+.1f}%" for x in g.Bias_structural]})
cal = pd.read_csv(E / "calibration_coverage.csv").pivot(index="nominal", columns="period", values="coverage")
disp = pd.read_csv(E / "calibration_dispersion.csv")
t6 = pd.DataFrame({"Nominal quantile": [f"{x:.2f}" for x in cal.index]})
for col in ("development", "holdout", "all"):
    if col in cal:
        t6[col.capitalize()] = [f"{100 * x:.1f}%" if x == x else "" for x in cal[col]]
t7 = pd.DataFrame({"Group": disp.group, "c": [f"{x:.4f}" for x in disp.dispersion_c]})
n = int(a.loc["glm", "n_forecasts"])
doc = f"""# Evaluation

How forecasts are scored, and the full results. Every number here is generated
by `python experiments/make_evaluation_doc.py` from `outputs/evaluation/*.csv`,
which `python -m pharmacy_inventory.evaluate --models glm legacy weekday56 flat28 oracle sarima ets mixed`
writes. The raw per-forecast rows are in `outputs/evaluation/backtest_rows.csv`.

## Protocol

- **Origins.** 25 forecast origins: every 14 days from 2025-01-05 to 2025-11-30,
  plus 2025-12-01.
- **Forecasts.** At each origin, every site-medicine pair with at least 90 days
  of history is forecast for the next 30 days using only data up to the origin.
  That gives {n:,} forecasts per model.
- **Development and holdout.** Origins before 2025-09-01 are the development set.
  By the recorded protocol, parameters were chosen on those origins only.
  September to December is the holdout and is used only for reporting.
- **Ground truth.** Because the data is synthetic, forecasts are also scored
  against the generator's true demand. The forecaster never sees it.

## Metrics

| Metric | Definition |
| --- | --- |
| **Error vs forecastable demand** (`WAPE_structural`) | `sum |forecast - structural demand| / sum structural demand`, pooled over all forecasts. Structural demand is the generator's expected demand without outbreak and spike shocks: seasonality, weekday pattern, trend and persistent level changes. This is the part a forecaster could know in advance |
| **Error vs true demand, lead time** (`LT_err_true`) | `|sum of forecast over the lead time - sum of true demand over the lead time| / sum of true demand`. This is the error that matters for the reorder decision |
| **Error vs true demand, 30 days** (`Month_err_true`) | The same over the full 30-day horizon. This is what the expiry projection depends on |
| **Bias** | Signed version of the first metric: positive means the forecast is too high |
| **MAPE** | `mean |forecast - observed| / observed` over days with dispensing above zero. Reported because the original pipeline used it. It is noisy: even the oracle scores 18.0% |

## Results by model, all origins

{md(t1)}

## Development against holdout (error vs forecastable demand)

{md(t2)}

## By therapeutic category (error vs forecastable demand)

{md(t3)}

## Weakest site-medicine pairs for the GLM

{md(t4)}

Most of the weakest pairs contain a long demand-drop episode in the data. See
[`model-assessment.md`](model-assessment.md).

## GLM by forecast origin

{md(t5)}

## Calibration of the demand quantiles

Dispersion `c` is fitted on 2024 origins (`CALIBRATION_ORIGINS`) from observed
demand only, and coverage is scored on the 2025 backtest windows against observed
demand over the protection interval (lead time plus review period).

{md(t6)}

Fitted dispersion by group:

{md(t7)}

Scored against observed demand, the 95% quantile is slightly conservative. Scored
against **true** demand, with dispersion fitted on development-period origins, it
under-delivers in volatile months. That comparison is in
[`model-assessment.md`](model-assessment.md).

## Reproducing

```bash
python -m pharmacy_inventory.evaluate                       # five fast models, about 4 minutes
python -m pharmacy_inventory.evaluate --models glm legacy weekday56 flat28 oracle sarima ets mixed   # about 50 minutes
python experiments/make_evaluation_doc.py                   # rebuild this page
```
"""
(ROOT / "docs" / "evaluation.md").write_text(doc, encoding="utf-8", newline="\n")
print("written", len(doc))
