# Methodology

This document explains how each component works, why it was designed that way,
and what else could have been done. Parameter names refer to
`pharmacy_inventory/config.py`.

Notation: `l` is a site, `m` a medicine, `d` a day, `y(l,d)` units dispensed,
`L` the lead time in days, `R` the review period (1 day), and `F` a forecast
total over a window.

## 1. Observing demand: censoring

**Problem.** The ledger records units dispensed. That equals demand only while
the shelf is stocked. On a day the shelf runs empty, dispensing is a lower bound
on demand, not a measurement of it.

**Rule** (`data.observed_panel`). A site-medicine day is *censored* if

- it has no row in `demand_daily.csv` (the dataset documents that a missing day
  means zero stock), or
- end-of-day stock is zero.

Censored days are excluded from fitting. Dispensed units are never replaced with
a guess.

**Why not zero-fill.** The original pipeline filled missing days with zero. In
the data, stock-outs are caused by demand spikes and late deliveries, so they
fall when demand is high. Zero-filling teaches the model that demand drops
exactly then. The original forecaster added a patch for it (switch to non-zero days when
five or more of the last 28 days are zero), which fixes the level but leaves the
seasonal and weekday estimates biased.

**Alternative.** A censored-likelihood (Tobit-style) fit treats a censored day as
"demand was at least this much" instead of dropping it. It uses more data and is
the principled version. The exclusion used here is simpler and loses little
because only 3.0% of site-medicine days are censored.

## 2. Forecasting demand

### 2.1 Model

For each medicine, one Poisson regression is fitted jointly over all sites that
stock it (`forecast.DemandForecaster`):

```
log E[y(l,d)] = a(l) + b t(d) + w(weekday(d))
                + sum_{k=1..3} [ s_k sin(2 pi k doy/365.25) + c_k cos(2 pi k doy/365.25) ]
                + sum_j g(l,j) 1[d >= tau(l,j)]
```

| Term | Meaning |
| --- | --- |
| `a(l)` | site intercept: how large the site is |
| `b t(d)` | linear trend, shared by the medicine's sites |
| `w(weekday)` | six weekday dummies, shared. Outpatient medicines fall roughly 40% to 55% at weekends in this dataset, ward medicines much less |
| Fourier pairs | smooth annual seasonality (`n_harmonics = 3`), shared |
| `g(l,j) 1[d >= tau(l,j)]` | step changes at detected level-shift dates, per site |

Fitting is ridge-penalised iteratively reweighted least squares in NumPy. The
penalty is 1.0 on the Fourier coefficients, 0.1 on trend and weekday terms, 0 on
site intercepts. All 27 medicines fit in about two seconds.

**Why pooled across sites.** Weekday pattern and seasonal shape are properties of
the medicine, not the site. Pooling pools their estimation noise away, and gives
a site with only 90 days of history a usable seasonal shape. Site intercepts and
level shifts keep the site-specific part.

**Why Poisson with a log link.** Daily dispensing counts are small non-negative
integers for most medicines, effects such as weekday and season are
multiplicative, and the log link keeps forecasts positive. Over-dispersion is not
modelled in the daily fit. It is handled afterwards, at the window level, by the
uncertainty layer (section 3).

### 2.2 Surges

Outbreak-like periods are real demand but not repeatable seasonality. If they
stay in the training data, a bad winter is absorbed into the seasonal profile
and forecast again next year.

**Detection** (`flag_surges`). Fit once, then flag a day when the centred 7-day
observed total exceeds the fitted total by more than `surge_z = 3` Poisson
standard deviations **and** by more than `surge_min_excess = 15%`, with a
two-day dilation either side. A run of flagged days longer than
`surge_max_days = 45` is a persistent shift, not a surge, and is left unflagged.
Flagged days get zero weight in the refit and in the level window.

### 2.3 Level shifts

A formulary change, a closed ward or a new programme moves demand permanently.
These are found per site by **binary segmentation** (`find_level_shifts`) on
weekly observed and fitted totals:

- A split is accepted if the Poisson log-likelihood gain exceeds a penalty of
  `shift_penalty x dispersion x log(n_weeks)`. The dispersion is estimated from
  week-to-week differences, so noisy series demand stronger evidence.
- Segments must last at least `shift_min_weeks = 4` weeks, at most
  `shift_max_count = 3` shifts per site are allowed, and shifts smaller than
  `shift_min_change = 0.2` in log ratio are ignored.

Detected shifts enter the regression as step dummies, so the shared seasonal
shape is estimated net of them. A shift also resets the window used for the
level correction below.

### 2.4 Level correction

The forecast is the model mean times a shrunk recent level ratio:

```
ratio = (sum of observed over recent clean days + K) / (sum of fitted + K),    K = level_prior_units = 30
forecast(d) = ratio x model_mean(d)
```

over the last `level_window_days = 42` uncensored, non-surge days of the current
segment. `K` pulls the ratio towards 1 when there is little recent data.

**Fast level-change test.** The weekly shift detector (2.3) needs about four weeks
of the new regime, so a drop or recovery would otherwise take one to two months to
reach the forecast. The level ratio therefore first runs a tail test. For windows
of 7, 14, ..., 42 days ending at the origin, it compares the window's observed to
fitted ratio `rho` with the ratio `rb` over the 56 days before it (outbreak days
excluded from the baseline, so the end of an outbreak is not mistaken for a drop):

```
LLR = 2 (Y ln(rho / rb) - (rho - rb) F) / phi,       Y, F = observed, fitted over the window
accept the best window if LLR >= tail_z^2 (3.5^2) and |ln(rho / rb)| >= 0.2
```

If a window is accepted, `ratio` is taken over that window alone. Drops are
accepted from 7 days. A rise is accepted early only when it recovers at least half
of the most recent detected drop (`tail_rebound_fast`), because an outbreak looks
the same as any other rise at onset. Other rises wait for the weekly detector.
Accepting every rise early was measured: backtest error rose from 4.6% to 10.2%.
A stricter option, `tail_rise_sustained`, accepts a rise only if every week of its
window and the last three days are elevated. It was also measured and left off:
it helps a lasting rise but wrongly accepts a four-week surge that then ends
(see `docs/model-assessment.md`, section 4.2).
If the weekly detector has already placed a shift just before the true change,
the baseline inside the segment can be too short for the test, which then falls
back to the 42-day window. `tail_z = 0` switches the test off.

### 2.5 Alternatives considered

| Alternative | Strength | Why it was not the main method |
| --- | --- | --- |
| SARIMA / ETS per series (the legacy models) | Standard, no feature design | One fit per series cannot share seasonality across sites, treats censored days as data, and anchors on the last observed week, so the same-weekday dip of one noisy day can be carried forward. A full backtest takes about 40 minutes, against about one minute for the GLM |
| Gradient-boosted trees on lagged features | Flexible, handles many covariates | Needs far more history than two years of daily data to learn annual seasonality, gives no natural uncertainty |
| Prophet-style additive model | Handles holidays, changepoints | Similar structure to this model but with Gaussian noise by default, which suits counts of 5 to 50 per day poorly |
| Hierarchical Bayesian count model | Shares strength across sites and categories, gives full uncertainty | The natural next step. Slower to fit and to maintain, and the point forecast gain over pooled GLM is likely small |
| Croston / TSB | Designed for intermittent demand | Relevant for the lowest-volume items (for example vancomycin, morphine). Not tried here |
| Neural sequence models | Capture nonlinear interactions | Too little data per series, and hard to explain to pharmacy staff |

## 3. Uncertainty

**Model** (`uncertainty`). Demand over a window is negative binomial with mean `F`
and variance

```
Var = F + c F^2
```

The first term is day-to-day Poisson noise. The second is forecast error: the
forecast is off by a relative amount that does not average out over the window.
`c` is the squared relative forecast error.

**Estimation.** Per therapeutic category, by the method of moments from
rolling-origin backtests:

```
c = max(c_min, sum((A - F)^2 - F) / sum(F^2))
```

`A` is observed demand over the window. Only windows with no censored day are
used, so `c` needs no ground truth and could be computed on real data. The floor
`c_min = 0.0005` stops the model from claiming a forecast is better than about 2%
accurate. Estimated values on this dataset range from 0.022 (cardiovascular) to
0.064 (analgesics).

**Quantiles and shortfalls.** Order quantities use the negative binomial quantile.
The expiry projection uses a gamma approximation with the same mean and variance
to get closed forms for `P(D < x)` and the expected shortfall `E[(x - D)+]`. Both
were checked against Monte Carlo draws (`tests/test_uncertainty.py`).

**Known weakness.** Out of sample, the 95% quantile covers 97.0% and the 50%
quantile covers 37.6% of realised lead-time demand (see `evaluation.md`). The
upper tail is slightly conservative and the centre is too skewed. A direct
quantile model, or conformal prediction on the backtest residuals, would fit the
shape better.

## 4. Reorder policy

**New policy** (`policy.new_policy`), evaluated at each review:

1. **Protection interval** `P = L + R`. An order placed today arrives after `L`
   days and the next chance to order is `R` days later, so stock has to cover
   demand over `P`.
2. **Order-up-to level** `S = q_alpha(demand over P)`, where `q_alpha` is the
   negative binomial quantile at the target service level `alpha = 0.95`. This is
   a stated service level, not a flat 20% buffer.
3. **Inventory position** `IP = usable stock + open orders`. *Usable* stock is
   what the expiry projection says will be consumed before it expires (section 5).
   Stock that will expire on the shelf is not cover.
4. **Order** `Q = S - IP`, rounded up to the pack size. The pack size is the GCD
   of all receipt quantities observed for the medicine.
5. **Expiry cap.** A new receipt is assumed to arrive with the 25th percentile of
   the combination's observed dating (`DATING_QUANTILE`), and must be consumable
   with a 14-day margin (`EXPIRY_BUFFER_DAYS`) after the stock ahead of it. `Q` is
   cut to what forecast demand can absorb in that time, in whole packs and never
   below one pack when an order is needed.

**Legacy rule.** `reorder point = daily rate x L x 1.2`, `order = reorder point -
on hand - on order`, rounded up to the pack size. The 20% is the same for every
medicine whatever its forecast accuracy, and `on hand` counts stock that will
expire.

**Alternatives.** An `(s, S)` or `(R, S)` policy tuned by simulation, newsvendor
cost minimisation using unit cost and a stock-out penalty (this would replace the
fixed 95% with a per-medicine service level), or stochastic dynamic programming.
Each needs either a cost model or a simulator, which is why the simulator is the
first roadmap item.

## 5. Expiry projection

**Problem.** Alert tiers based on days to expiry (30 / 60 / 90) ignore demand: a
batch 25 days from expiry that will be used next week is flagged, and a batch 200
days out that the site cannot possibly consume is not.

**Method** (`expiry.project_batches`). Sort a site-medicine pair's batches by
expiry date (first-expiry-first-out). Let `M(t)` be forecast cumulative demand to
day `t`. Batch `b` with quantity `q_b` can only absorb demand that arrives before
it expires and that earlier batches did not absorb:

```
used_b  = min(q_b, M(expiry_b - 1) - used_before_b)
waste_b = q_b - used_b
```

**Uncertainty.** With demand to the expiry date modelled as above:

```
P(waste_b > 0) = P(D < used_before_b + q_b)
E[waste_b]     = E[(used_before_b + q_b - D)+] - E[(used_before_b - D)+]
```

The configured waste-risk tiers are `P(waste) >= 0.50` for high and `>= 0.15` for medium (`WASTE_RISK_HIGH`, `WASTE_RISK_MEDIUM`).

**Limit.** The projection assumes strict FEFO dispensing and ignores returns and
transfers. A real pharmacy deviates from FEFO, which makes projected waste a
lower bound.

## 6. Evaluation design

- **Rolling origin.** Forecasts are made from 25 origins between 2025-01-05 and
  2025-12-01 using data up to each origin only, each for 30 days.
- **Development and holdout.** Origins before 2025-09-01 were used to choose
  parameters. September to December were held out and used only for reporting.
- **Eligibility.** A site-medicine pair is forecast once it has 90 days of
  history.
- **Two kinds of metric.** Observed-data metrics (MAPE, MAE, WAPE on uncensored
  days) are available on any dataset. Ground-truth metrics compare with the
  generator's true demand and are available only here.
- **Structural demand.** The headline metric scores against the part of expected
  demand that is forecastable in principle: seasonality, weekday pattern, trend
  and persistent level changes. Outbreak and spike timing is excluded because no
  method can foresee it.
- **Baselines.** The original forecaster, two naive models and the oracle
  (true structural demand). The oracle bounds what any forecaster can achieve.

Metric definitions and full results are in [`evaluation.md`](evaluation.md).

## 7. Reproducibility

Everything is deterministic. The generator is seeded (`SEED = 20241207`), the
forecaster has no random component, and `tests/test_generator.py` checks that
regenerating the data reproduces the shipped files exactly. The evaluation
writes every row it scores to `outputs/evaluation/backtest_rows.csv`, so any
summary can be recomputed.
