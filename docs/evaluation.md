# Evaluation

How forecasts are scored, and the full results. Every number here is generated
by `python -m pharmacy_inventory.evaluate --models glm legacy weekday56 flat28 oracle sarima ets mixed`
and can be recomputed from `outputs/evaluation/backtest_rows.csv`.

## Protocol

- **Origins.** 25 forecast origins: every 14 days from 2025-01-05 to 2025-11-30,
  plus 2025-12-01.
- **Forecasts.** At each origin, every site-medicine pair with at least 90 days
  of history is forecast for the next 30 days using only data up to the origin.
  That gives 1,991 forecasts per model.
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

| Model | Error vs forecastable demand | Error vs true demand, lead time | Error vs true demand, 30 days | Bias | MAPE (daily, observed) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled Poisson GLM (this project) | 4.6% | 8.5% | 6.6% | +0.9% | 19.6% |
| Original forecaster (weekday x level x seasonal lift) | 13.5% | 15.4% | 12.2% | +2.4% | 24.5% |
| SARIMA(1,0,1)(1,1,1)[7] | 12.6% | 12.6% | 13.0% | +3.6% | 24.6% |
| Holt-Winters ETS (damped trend, weekly) | 12.2% | 12.2% | 12.4% | +2.2% | 24.8% |
| Category rule: ETS for antibiotics, SARIMA otherwise | 12.1% | 12.1% | 12.4% | +3.1% | 24.4% |
| Naive: weekday mean, last 56 days | 12.8% | 12.4% | 11.7% | +5.4% | 25.2% |
| Naive: flat mean, last 28 days | 19.1% | 11.3% | 10.9% | +3.7% | 31.3% |
| Oracle (true structural demand) | 0.0% | 7.7% | 5.6% | +0.0% | 18.0% |

## Development against holdout (error vs forecastable demand)

| Model | Development (Jan-Aug) | Holdout (Sep-Dec) | All origins |
| --- | ---: | ---: | ---: |
| Pooled Poisson GLM (this project) | 5.1% | 3.4% | 4.6% |
| Original forecaster (weekday x level x seasonal lift) | 13.9% | 12.6% | 13.5% |
| SARIMA(1,0,1)(1,1,1)[7] | 14.1% | 8.9% | 12.6% |
| Holt-Winters ETS (damped trend, weekly) | 13.7% | 8.7% | 12.2% |
| Category rule: ETS for antibiotics, SARIMA otherwise | 13.5% | 8.7% | 12.1% |
| Naive: weekday mean, last 56 days | 14.3% | 9.4% | 12.8% |
| Naive: flat mean, last 28 days | 20.0% | 17.1% | 19.1% |
| Oracle (true structural demand) | 0.0% | 0.0% | 0.0% |

## By therapeutic category (error vs forecastable demand)

| Category | GLM | Original | SARIMA | ETS | Mixed rule | Weekday 56d | Flat 28d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Analgesics | 3.2% | 12.6% | 10.8% | 9.5% | 10.8% | 9.6% | 22.6% |
| Antibiotics | 6.9% | 21.3% | 24.6% | 22.3% | 22.2% | 24.4% | 30.7% |
| Cardiovascular | 3.0% | 8.8% | 7.1% | 7.9% | 7.1% | 8.0% | 10.4% |
| Diabetes | 4.7% | 12.1% | 7.3% | 8.9% | 7.3% | 7.9% | 10.1% |
| Respiratory | 8.8% | 15.7% | 15.5% | 16.3% | 15.5% | 18.5% | 25.0% |

## Weakest site-medicine pairs for the GLM

| Site | Medicine | Error | Bias |
| --- | ---: | ---: | ---: |
| LOC02 | MED002 Azithromycin 250 mg tablet | 27.8% | +0.7% |
| LOC03 | MED003 Cephalexin 500 mg capsule | 26.3% | -1.9% |
| LOC01 | MED022 Insulin glargine 100 IU/mL pen | 18.7% | -12.2% |
| LOC03 | MED007 Vancomycin 500 mg vial | 14.4% | +10.7% |
| LOC03 | MED027 Montelukast 10 mg tablet | 11.3% | +9.2% |
| LOC01 | MED024 Salbutamol inhaler 100 mcg | 10.0% | +2.0% |
| LOC02 | MED024 Salbutamol inhaler 100 mcg | 9.9% | +4.7% |
| LOC03 | MED026 Prednisolone 5 mg tablet | 9.9% | +4.2% |

All four weakest pairs contain a long demand-drop episode in the data. See
[`model-assessment.md`](model-assessment.md).

## GLM by forecast origin

| Origin | Error | Bias |
| --- | ---: | ---: |
| 2025-01-05 | 6.2% | +3.1% |
| 2025-01-19 | 9.7% | +8.5% |
| 2025-02-02 | 9.6% | +8.7% |
| 2025-02-16 | 8.9% | +7.5% |
| 2025-03-02 | 6.3% | +3.2% |
| 2025-03-16 | 5.5% | -0.8% |
| 2025-03-30 | 6.1% | -3.1% |
| 2025-04-13 | 5.0% | -2.5% |
| 2025-04-27 | 3.7% | +0.3% |
| 2025-05-11 | 3.7% | +2.0% |
| 2025-05-25 | 3.2% | +1.4% |
| 2025-06-08 | 3.2% | -0.7% |
| 2025-06-22 | 3.1% | -2.1% |
| 2025-07-06 | 3.1% | -2.1% |
| 2025-07-20 | 3.5% | -1.0% |
| 2025-08-03 | 3.7% | -0.1% |
| 2025-08-17 | 4.0% | +1.1% |
| 2025-08-31 | 3.3% | -0.1% |
| 2025-09-14 | 3.2% | -1.2% |
| 2025-09-28 | 3.6% | -2.2% |
| 2025-10-12 | 4.1% | -2.0% |
| 2025-10-26 | 3.3% | -1.0% |
| 2025-11-09 | 2.4% | +0.2% |
| 2025-11-23 | 2.9% | +1.6% |
| 2025-12-01 | 2.7% | +1.3% |

## Calibration of the demand quantiles

Dispersion `c` is fitted on 2024 origins (`CALIBRATION_ORIGINS`) from observed
demand only, and coverage is scored on the 2025 backtest windows against observed
demand over the protection interval (lead time plus review period).

| Nominal quantile | Development | Holdout | All |
| --- | ---: | ---: | ---: |
| 0.50 | 37.8% | 37.2% | 37.6% |
| 0.80 | 89.8% | 98.6% | 92.3% |
| 0.90 | 94.0% | 99.6% | 95.6% |
| 0.95 | 95.9% | 99.8% | 97.0% |

Fitted dispersion by group:

| Group | c |
| --- | ---: |
| ALL | 0.0429 |
| Analgesics | 0.0638 |
| Antibiotics | 0.0613 |
| Cardiovascular | 0.0219 |
| Diabetes | 0.0328 |
| Respiratory | 0.0606 |

Scored against observed demand, the 95% quantile is slightly conservative. Scored
against **true** demand, with dispersion fitted on development-period origins, it
under-delivers in volatile months. That comparison is in
[`model-assessment.md`](model-assessment.md).

## Reproducing

```bash
python -m pharmacy_inventory.evaluate                       # five fast models, about 4 minutes
python -m pharmacy_inventory.evaluate --models glm legacy weekday56 flat28 oracle sarima ets mixed   # about 50 minutes
```
