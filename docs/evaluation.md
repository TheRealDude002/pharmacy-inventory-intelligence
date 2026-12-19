# Evaluation

How forecasts are scored, and the full results. Every number here is generated
by `python experiments/make_evaluation_doc.py` from `outputs/evaluation/*.csv`,
which `python -m pharmacy_inventory.evaluate --models glm legacy weekday56 flat28 oracle sarima ets mixed`
writes. The raw per-forecast rows are in `outputs/evaluation/backtest_rows.csv`.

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
| Pooled Poisson GLM (this project) | 4.5% | 8.4% | 6.5% | +1.0% | 19.5% |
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
| Pooled Poisson GLM (this project) | 5.0% | 3.2% | 4.5% |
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
| Analgesics | 3.7% | 12.6% | 10.8% | 9.5% | 10.8% | 9.6% | 22.6% |
| Antibiotics | 6.9% | 21.3% | 24.6% | 22.3% | 22.2% | 24.4% | 30.7% |
| Cardiovascular | 2.7% | 8.8% | 7.1% | 7.9% | 7.1% | 8.0% | 10.4% |
| Diabetes | 3.9% | 12.1% | 7.3% | 8.9% | 7.3% | 7.9% | 10.1% |
| Respiratory | 8.3% | 15.7% | 15.5% | 16.3% | 15.5% | 18.5% | 25.0% |

## Weakest site-medicine pairs for the GLM

| Site | Medicine | Error | Bias |
| --- | ---: | ---: | ---: |
| LOC02 | MED002 Azithromycin 250 mg tablet | 24.2% | +3.9% |
| LOC03 | MED007 Vancomycin 500 mg vial | 23.1% | +11.2% |
| LOC03 | MED003 Cephalexin 500 mg capsule | 19.0% | +2.7% |
| LOC01 | MED007 Vancomycin 500 mg vial | 17.4% | +4.9% |
| LOC02 | MED007 Vancomycin 500 mg vial | 15.9% | +1.7% |
| LOC02 | MED008 Ceftriaxone 1 g vial | 15.3% | +5.7% |
| LOC03 | MED008 Ceftriaxone 1 g vial | 15.2% | +5.3% |
| LOC01 | MED008 Ceftriaxone 1 g vial | 13.8% | +3.2% |

Most of the weakest pairs contain a long demand-drop episode in the data. See
[`model-assessment.md`](model-assessment.md).

## GLM by forecast origin

| Origin | Error | Bias |
| --- | ---: | ---: |
| 2025-01-05 | 5.4% | +2.9% |
| 2025-01-19 | 8.8% | +7.6% |
| 2025-02-02 | 9.0% | +8.2% |
| 2025-02-16 | 8.9% | +7.5% |
| 2025-03-02 | 6.3% | +3.2% |
| 2025-03-16 | 5.4% | -0.6% |
| 2025-03-30 | 5.8% | -2.7% |
| 2025-04-13 | 4.4% | -2.6% |
| 2025-04-27 | 3.7% | +0.5% |
| 2025-05-11 | 3.9% | +2.2% |
| 2025-05-25 | 3.3% | +1.4% |
| 2025-06-08 | 3.3% | -0.8% |
| 2025-06-22 | 3.2% | -2.1% |
| 2025-07-06 | 3.2% | -2.1% |
| 2025-07-20 | 3.6% | -0.8% |
| 2025-08-03 | 3.8% | +0.1% |
| 2025-08-17 | 3.5% | +2.0% |
| 2025-08-31 | 3.6% | -0.1% |
| 2025-09-14 | 3.4% | -1.1% |
| 2025-09-28 | 3.7% | -2.0% |
| 2025-10-12 | 3.5% | -1.2% |
| 2025-10-26 | 2.8% | -0.2% |
| 2025-11-09 | 2.7% | +0.5% |
| 2025-11-23 | 3.3% | +1.7% |
| 2025-12-01 | 3.1% | +1.6% |

## Calibration of the demand quantiles

Dispersion `c` is fitted on 2024 origins (`CALIBRATION_ORIGINS`) from observed
demand only, and coverage is scored on the 2025 backtest windows against observed
demand over the protection interval (lead time plus review period).

| Nominal quantile | Development | Holdout | All |
| --- | ---: | ---: | ---: |
| 0.50 | 38.8% | 40.7% | 39.4% |
| 0.80 | 89.2% | 99.0% | 92.0% |
| 0.90 | 93.7% | 99.6% | 95.4% |
| 0.95 | 95.9% | 99.6% | 97.0% |

Fitted dispersion by group:

| Group | c |
| --- | ---: |
| ALL | 0.0371 |
| Analgesics | 0.0588 |
| Antibiotics | 0.0557 |
| Cardiovascular | 0.0183 |
| Diabetes | 0.0208 |
| Respiratory | 0.0539 |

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
