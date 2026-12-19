# Model assessment

An honest account of what the demand model does, where it is right and wrong,
and how it compares with other approaches. Results are labelled **measured**
(run through the same backtest, code in [`experiments/`](../experiments)) or
**estimated** (not run, with the basis for the estimate stated).

All measurements use the synthetic dataset and the 25-origin rolling backtest
described in [`evaluation.md`](evaluation.md). Read [section 8](#8-how-far-to-trust-these-numbers)
before using any figure outside this repository.

## 1. Summary

- **The forecaster is strong on this data and near its ceiling.** Against the
  forecastable part of demand it is off by 4.6%. The original forecaster is off by
  13.5%, and SARIMA, ETS and the category rule built on them by 12.1% to 12.6%.
- **Almost all the remaining error is outbreaks and demand spikes, which no
  forecaster can see coming.** They account for essentially all of the squared
  error over a lead time. Day-to-day randomness accounts for about 3%. So better
  point forecasts have little left to give. The ceiling (an oracle that knows the
  true underlying demand) is 7.7% lead-time error against the model's 8.6%.
- **Three design choices carry the result.** Excluding stock-out days, pooling
  across sites, and down-weighting outbreaks each roughly double the error when
  removed.
- **The model is weakest in three places:** the first month or two after demand
  drops sharply (forecasts run far too high until the model notices; fast
  detection, section 4.2, cut that to about a week), series with under a year of
  history, and the tails of its uncertainty.
- **In stock terms** the original forecaster needs about 63% more safety stock than
  the GLM to reach the same 95% service, and the SARIMA/ETS rule needs about 50%
  more. Those differences are statistically clear. Differences among the top GLM
  variants are not.
- **No other method family measured here beats it,** and none of the ones I could
  not run is likely to by more than a small margin on forecast accuracy. The
  largest remaining gains are in the uncertainty layer, in reacting faster to
  demand drops, and in using outside signals for outbreaks.

## 2. What the model gives us

| It provides | Quality |
| --- | --- |
| A daily demand forecast for 30 days for every site-medicine pair with at least 90 days of history | Strong. Error is flat across the horizon (4.1% for days 1 to 3, 4.9% for days 22 to 30) |
| Weekday and annual seasonal shape, shared across a medicine's sites | Strong. Error does not vary by weekday (4.5% to 4.7%) |
| Robustness to stock-outs, missing records and outbreaks | Strong. This is what separates it from the alternatives (section 5) |
| Demand quantiles for ordering | Adequate. Delivers about 94% service at a nominal 95%, but the tails are too thin at higher targets |
| Recognition of sustained level changes | Drops and recoveries after drops: about a week. Other rises: 6 to 8 weeks |

It does not provide: a forecast for series with under 90 days of history, a
forecast of when an outbreak will start, any substitution between medicines, or a
measured effect on waste. The inventory simulation ([`simulation.md`](simulation.md))
measures stock-outs and stock held, but its waste is identical under every policy.

## 3. Where it is right

Error against forecastable demand, pooled over 1,991 forecasts (**measured**).

| Slice | Error | Bias |
| --- | ---: | ---: |
| Days 1 to 3 of the horizon / days 22 to 30 | 4.1% / 4.9% | +0.8% / +0.8% |
| Highest-volume quartile of series | 3.4% | +0.5% |
| Series with over 550 days of history | 3.0% | -0.2% |
| Cardiovascular / analgesic medicines | 3.0% / 3.2% | +0.6% / 0.0% |
| Typical day (no outbreak, spike or drop), error against true demand | 11.0% | +0.3% |
| Holdout period (Sep to Dec) | 3.2% | -0.4% |
| Median site-medicine pair | 5.0% | |

Only 6% of site-medicine pairs have an error above 10%.

## 4. Where it is wrong

Ordered by how much it matters.

### 4.1 Outbreaks and spikes (unavoidable, and the dominant error)

Over the lead-time window, the squared forecast error splits (**measured**):

| Source | Share of squared error |
| --- | ---: |
| Outbreak and spike timing | about 102% |
| Model error | about 14% |
| Day-to-day Poisson noise | about 3% |
| Overlap (the model partly tracks shocks) | about -19% |

On outbreak days the forecast is 28.5% below true demand, and on spike days 57%
below. That is by design, since the model down-weights outbreaks so they do not
contaminate the seasonal profile. It does mean the reorder policy depends on the
uncertainty layer to protect against them, not on the forecast.

### 4.2 Reacting to sustained demand drops

The four weakest site-medicine pairs (error 14% to 28%) each carry a 45% to 70%
demand cut lasting six to twelve months. These four are 5% of forecasts, with
an error of 25.0% against 4.2% for the other 77 pairs. Forecast bias by
position relative to the start of the drop (**measured**, four episodes, so
indicative only):

| Origin position | Bias over next 30 days |
| --- | ---: |
| Within 30 days before the drop starts | +80% |
| 0 to 14 days after | +141% |
| 15 to 30 days after | +28% |
| 31 to 60 days after | +21% |
| 61 to 120 days after | 0% |
| 120+ days after (includes recovery) | -11% |

The table above is from before the fast level-change test. Two causes. A drop
cannot be anticipated, so the first forecasts after it are wrong whatever the
method. After that, the weekly level-shift detector needs about four weeks in the
new regime and the level correction uses a 42-day window, so recognition took four
to eight weeks. When demand recovered, the model lagged in the other direction,
which is where the simulation's stock-outs came from.

**Fix: fast level-change test** (`tail_z`, see [`methodology.md`](methodology.md)).
It compares the last 7 to 42 days with the baseline before them and, if the change
is significant, takes the level from that window alone. Drops are accepted from 7
days. Rises are accepted early only as recoveries after a drop, because outbreaks
look identical at onset. **Measured:**

| Test | Before | After |
| --- | ---: | ---: |
| Backtest error, all origins | 4.56% | 4.47% |
| Backtest error, holdout | 3.38% | 3.19% |
| The four drop-episode pairs | 24.95% | 19.80% |
| All other pairs | 4.14% | 4.16% |
| Controlled bench, error 7 days after a drop | 71% | 10% |
| Controlled bench, error 7 days after a recovery | 56% | 17% |
| Controlled bench, no-change controls | 2.7% | 2.7% (identical) |
| Simulation, stock-out days | 105 | 65 |

The bench injects 24 drops, 24 rises, 24 temporary drops that end, and 24
no-change controls into ordinary series
([`experiments/level_change_bench.py`](../experiments/level_change_bench.py)).
The naive version, accepting every rise quickly, was measured and rejected: it
chased outbreaks and raised backtest error to 10.2%. Requiring a rise to last 28
days, tested as one 28-day window, still left error at 6.6%: a window that ends
soon after an outbreak averages elevated and normal days into a significant-looking
rise.

A stricter **sustained-rise rule** (`tail_rise_sustained`: every week of the window
and the last three days must be elevated) fixes that on the bench. A genuinely
lasting rise is picked up at 28 days instead of at 6 to 8 weeks (error 44% to
3.7%), with no cost on the no-change controls. On the real data it does not pay:

| Rise rule | Backtest error | Forecasts changed |
| --- | ---: | ---: |
| Not accepted early (default) | 4.47% | |
| Sustained, from 28 days | 4.66% | 5 of 1,991, all worse |
| Sustained, from 35 days | 4.48% | none to speak of |

One event causes nearly all the damage: a respiratory-illness spike stacked on
random outbreaks at one site, running about four weeks at 2 to 3 times normal
demand and then ending abruptly. Single random outbreaks last at most 24 days, but
longer surges exist, and while one is running it cannot be told from a lasting
rise. The forecast stayed high after it ended (bias +13% to +162%). The rule is
left off. What remains unsolved is a new persistent rise that is not a recovery:
it takes 6 to 8 weeks to be noticed (bench error about 44% until then), and
accepting it sooner costs more than it gains on this data.

**Checked on two worlds it was not developed on.** The generator was re-run with two
other seeds (101 and 202), which changes base volumes, noise and outbreaks while
keeping the same scenario schedule. Nothing was tuned on them
([`experiments/run_seed_check.py`](../experiments/run_seed_check.py),
`outputs/assessment/seed_check.csv`).

| | Original world | Seed 101 | Seed 202 |
| --- | ---: | ---: | ---: |
| Backtest error, fast test off to on | 4.56% to 4.47% | 7.08% to 6.87% | 5.88% to 5.78% |
| Drop-episode pairs, off to on | 24.95% to 19.80% | 33.99% to 29.38% | 30.58% to 24.61% |
| Other pairs, off to on | 4.14% to 4.16% | 6.59% to 6.46% | 5.43% to 5.44% |
| Stock-out days in the simulation, off to on | 105 to 65 | 147 to 110 | 117 to 76 |
| Stock-out days under the original rule | 607 | 661 | 584 |
| Change in average stock held | +$262 | +$41 | +$36 |

The same pattern appears in all three: the drop-episode pairs improve by 14% to 21%,
other pairs are unchanged, stock-out days fall by 25% to 38% (32% pooled, 369 to 251),
and stock held does not move. In each world the paired interval on stock-out days
touches zero (for example -0.43 to +0.01 percentage points for seed 101), so no single
world proves it, but the three agree in direction and size. The other worlds are harder
overall (backtest error 5.9% to 7.1%), and the original rule needs about four to six
times as many stock-out days as the new system in every one.

### 4.3 Short history

Training on less data costs accuracy quickly (**measured**, origins March to
December, training window artificially limited):

| Training data | Error vs forecastable demand |
| --- | ---: |
| All available (about 14 to 23 months) | 3.8% |
| Latest 365 days | 5.9% |
| Latest 300 days | 12.0% |
| Latest 250 days | 15.3% |

This is the main reason January and February 2025 are the weak months (10.1% and
6.4% against 3.0% to 3.8% in summer, with positive bias up to +8.9%): those origins
have about a year of history. Pairs introduced mid-way (new formulary additions)
sit in the same position. Excluding the four drop-affected pairs barely changes
the January and February error (8.0%), so drops are not the explanation there.

### 4.4 Tails of the uncertainty layer

With dispersion fitted on development-period origins from observed data only, and
scored against **true** demand (**measured**):

| Nominal service | Delivered, all origins | Development | Holdout |
| --- | ---: | ---: | ---: |
| 80% | 87.1% | 83.4% | 96.5% |
| 90% | 91.8% | 89.0% | 98.8% |
| 95% | 94.0% | 91.9% | 99.1% |
| 99% | 96.7% | 95.7% | 99.3% |

The quantile is fitted to ordinary variation, but outbreak shocks have a heavier
tail than a negative binomial. In volatile months the 95% target delivers about
92%. Closing that gap honestly costs stock: calibrating directly against true
demand reaches 94.9% in the development period and needs 31.1% excess stock
against 24.0% (about 7 percentage points more). Delivered service in the calm
holdout is 99%, so the same setting over-stocks in quiet periods. A regime-aware or
conformal layer would fix both.

### 4.5 Other

| Weakness | Evidence |
| --- | --- |
| Low-volume series | Lowest-volume quartile (14 units/day): error 7.9%, bias +1.9%, against 3.4% for the highest quartile |
| Respiratory and antibiotic medicines | 8.8% and 6.9%: sharper seasonality and more outbreak exposure |
| Positive bias in volatile periods | Over-forecasts before drops and in January and February. Matters for waste more than for stock-outs |

## 5. Which parts of the model matter

Each row removes or changes one component and re-runs the full backtest
(**measured**). Error is against forecastable demand. Baseline 4.6%.

| Variant | Error | Change | Lead-time error vs true | Reading |
| --- | ---: | ---: | ---: | --- |
| Full model | 4.6% | | 8.6% | |
| No outbreak (surge) handling | 10.7% | +134% | 10.4% | Outbreaks get baked into the seasonal profile and over-forecast the next year. The largest single component |
| No pooling across sites (one GLM per series) | 11.5% | +150% | 10.1% | A single year of one series cannot identify annual seasonality |
| Zero-fill stock-out days instead of excluding them | 9.2% | +100% | 13.0% | Bias falls to -4.5%: the model learns that demand drops when stock runs out. Needs 100% more excess stock than the full model for the same service |
| Only 1 annual harmonic | 7.2% | +58% | 10.6% | Too rigid |
| 2 annual harmonics | 5.2% | +12% | 9.3% | |
| 4 annual harmonics | 5.1% | +12% | 8.3% | Slightly better over a lead time, worse overall. 3 is a fair compromise |
| No level-shift detection | 4.9% | +6% | 8.8% | Helps, modestly. Costs 5% more excess stock without it |
| No recent-level correction | 4.3% | -5% | 8.5% | Slightly better accuracy but 11% more excess stock needed. Keep: it helps decisions |

## 6. Comparison with other methods

### 6.1 Measured

Same 25 origins, same 1,991 forecasts. "Excess stock" is the average amount by
which an order-up-to level, scaled by a per-category factor so that exactly 95% of
true lead-time demands are covered, exceeds true demand, as a percentage of
demand. Lower is better: it is the stock you hold above actual need to reach the
service target. Giving every model its own best-fitting factor keeps the
comparison fair. The `vs GLM` column is the relative difference, and the final
column is a paired bootstrap over origins (95% interval).

| Method | Error vs forecastable | Lead-time error vs true | 30-day error vs true | Bias | Excess stock | vs GLM | Distinguishable from GLM? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Pooled GLM (this project)** | **4.6%** | **8.6%** | **6.8%** | +0.9% | **27.2%** | | |
| GLM, partial pooling by category (strength 1,000) | 4.5% | 8.5% | 6.7% | +0.9% | 26.5% | -2.8% | Yes, small (-0.8 to -0.7 pts) |
| GLM + weekday-mean blend | 7.4% | 9.5% | 8.1% | +3.1% | 28.2% | +3.6% | No |
| Flat 28-day mean | 19.1% | 11.3% | 10.9% | +3.7% | 29.5% | +8.2% | No (-1.6 to +6.4 pts) |
| Intermittent demand (TSB) | 19.7% | 10.9% | 11.3% | +1.2% | 27.1% | -0.3% | No |
| Weekday mean, 56 days | 12.8% | 12.4% | 11.7% | +5.4% | 31.7% | +16.3% | Borderline |
| Pooled gradient boosting (LightGBM, Poisson) | 13.4% | 12.7% | 12.3% | +10.0% | 31.9% | +17.3% | No (-1.9 to +14.4 pts) |
| GLM, one model per series | 11.5% | 10.1% | 12.1% | +5.2% | 33.1% | +21.5% | Yes (+4.3 to +7.9 pts) |
| **SARIMA + ETS category rule (the older "production" rule)** | 12.1% | 12.1% | 12.4% | +3.1% | 41.0% | **+50.4%** | Yes (+10.5 to +16.8 pts) |
| SARIMA | 12.6% | 12.6% | 13.0% | +3.6% | 41.6% | +52.7% | Yes |
| Seasonal naive (same week last year) | 16.4% | 15.7% | 13.7% | +7.4% | 42.3% | +55.2% | Yes |
| **Original forecaster** | 13.5% | 15.4% | 12.2% | +2.4% | 44.3% | **+62.8%** | Yes (+11.9 to +23.3 pts) |
| Holt-Winters ETS | 12.2% | 12.2% | 12.4% | +2.2% | 45.2% | +66.1% | Yes |
| GLM that zero-fills stock-outs | 9.2% | 13.0% | 11.8% | -4.5% | 54.6% | +100.5% | Yes |
| Oracle (true structural demand) | 0.0% | 7.7% | 5.6% | 0.0% | 28.7% | +5.3% | |

In money terms, excess stock valued at unit cost averages $159 per site-medicine
protection window for the GLM, against $290 for the SARIMA/ETS rule, $312 for the
original forecaster and $562 for the zero-fill variant. Treat that as a ranking
of cost, not as an annual saving: the number of windows per year differs by
medicine and I have not annualised it.

Notes on reading the table:

- **The decision metric flatters simple recency methods.** A flat 28-day mean and
  a TSB forecast sit within a few percent of the GLM on lead-time excess stock,
  and the gap is not statistically distinguishable, even though their forecasts
  are four times less accurate. Over a 7 to 21 day lead time the outcome is
  dominated by outbreak and spike timing, which these methods handle no worse.
  Their weakness shows over 30 days (10.9% against 6.8%), which is the horizon the
  expiry projection relies on. A reorder-only comparison would understate the
  GLM's advantage.
- **The oracle needs more stock than the GLM (28.7% against 27.2%).** The oracle
  forecasts structural demand and never anticipates shocks, while the GLM's
  recent-level correction partly tracks them. It means forecast accuracy has run
  out of room for stock reduction. What is left is shock handling.
- **Removing outbreak handling lowers excess stock** (26.0% against 27.2%, not
  distinguishable). Over-forecasting acts as an accidental buffer. The cost
  appears as +6.2% bias, which feeds waste and the expiry projection.
- **Blending the GLM with weaker models makes it worse.** Every blend measured
  (with GBM, weekday mean, original forecaster) has higher error than the GLM
  alone, because the partners are much less accurate.
- **The pooled GBM is one implementation, not a verdict on the family.** It was
  trained on two years of daily data with last-year-same-week features. Its +10%
  bias suggests it learns outbreak periods as normal. With surge cleaning and more
  tuning it would improve, but it starts from a poor position for annual
  seasonality with at most two cycles per series.

### 6.2 Estimated (not run)

I could not run these here (no GPU or Bayesian toolchain installed, no external
signals in the data), or did not run them because a measured proxy answers the
question. The numbers are estimates anchored on the measurements above, with a
range and a confidence level. Treat them as informed guesses, not results.

| Method | Estimated error vs forecastable | Estimated excess stock vs GLM | Basis | Confidence |
| --- | ---: | ---: | --- | --- |
| Negative binomial or quasi-Poisson GLM | 4.4% to 4.8% | -2% to +2% | Same mean model as the Poisson GLM. Only the weighting of high-volume days changes | High |
| Full hierarchical Bayesian count model (site, medicine, category pooling plus step terms) | 4.2% to 4.6% (5.0% to 5.5% with one year of data) | -3% to 0% | Measured: simple category pooling gives -2% overall, -11% with 365 days of data and -18% with 300 days. Posterior intervals would also improve the tails | Medium |
| Regression with ARIMA errors or dynamic harmonic regression | 4.3% to 4.7% | -5% to 0% | The GLM is 28% low on outbreak days, 8% of days. An autoregressive term recovers part of that, only after onset | Low to medium |
| Bayesian change-point or CUSUM level detection | 4.2% to 4.5% | -3% to 0% | Measured ceiling: if the four drop-affected pairs scored like the others, overall error would be 4.2%. Realistic gain is about half of that. The larger benefit is on projected waste | Medium |
| Prophet, one model per series | 11% to 17% | +25% to +60% | Measured proxies: per-series GLM 11.5%, SARIMA 12.6%. Prophet has the same one-year seasonality problem and no outbreak handling | Low to medium |
| Theta, STL-ETS, TBATS | 11% to 14% | +50% to +70% | Same family as the measured ETS (12.2%) and SARIMA (12.6%) | Medium |
| Tuned global gradient boosting with surge cleaning | 7% to 12% | +3% to +20% | Measured untuned: 13.4%. Needs outbreak-cleaned targets and more seasonal history | Low |
| DeepAR, TFT, N-HiTS | 9% to 15% | +10% to +45% | Roughly 50,000 observations across 81 series is small for deep models. Expect the GBM class | Low |
| Pre-trained foundation models, zero-shot (Chronos, TimesFM, Moirai) | 9% to 14% | +10% to +45% | They track level and weekday pattern well but cannot learn annual seasonality from at most two cycles. Quantiles come free, calibration unknown | Low |
| Outside outbreak signal added to the GLM (for example syndromic or community case counts) | lead-time error 8.6% to about 6.5% to 7.5% | -13% to -29% | Shocks are nearly all the lead-time error. If a signal explains 25% to 50% of shock variance, RMSE falls by 13% to 29% | Low. Requires data this repository does not have |

For the decision layer, a measured result rather than an estimate: reaching 95%
true service in volatile months costs about 7 percentage points more excess stock
than the current negative-binomial layer, as set out in [4.4](#44-tails-of-the-uncertainty-layer).

## 7. What would improve it, in order

| # | Change | Expected effect | Basis |
| --- | --- | --- | --- |
| 1 | ~~Faster detection of demand level changes (drops and recoveries)~~ | Backtest error 4.56% to 4.47%, stock-out days 105 to 65 in the simulation (oracle: 21) | **Done.** Measured, see 4.2. A new persistent rise is still slow |
| 2 | Partial pooling of seasonal shape within a therapeutic category | -2% error overall, -11% to -18% for series with under a year of history | **Done.** Measured. Most useful for new formulary additions |
| 3 | Replace the negative-binomial quantile with a regime-aware or conformal layer fitted to true-demand residuals | Delivered service matches the target. Costs about 7 points of stock in volatile months | Measured gap in 4.4. In the simulation the 95% target delivers 99.7% fill, so this matters less than it first looked |
| 4 | Test waste: simulate short-dated supply and demand collapses | Shows whether the expiry-aware cap earns its place | Not measured: the baseline simulation produced no policy-driven waste |
| 5 | External outbreak signals | -13% to -29% excess stock if the signal is good | Estimate, needs data |
| 6 | Evaluate on real dispensing data | Tests everything above | None |

The forecast model family does not need replacing. Nothing measured beats it, and
for the estimated alternatives the plausible upside on accuracy is under one
percentage point.

## 8. How far to trust these numbers

- **The dataset is synthetic and favours this model.** The generator draws demand
  from smooth seasonal curves, weekday factors and Poisson noise, with outbreaks
  as multiplicative bumps and drops as steps. The GLM's structure matches that
  closely. Real dispensing has formulary changes, shortages, substitution and
  prescriber behaviour that none of the models here are built for.
- **Which findings should transfer.** The ranking of components (excluding
  stock-outs, pooling across sites, down-weighting outbreaks) rests on
  statistical logic that does not depend on the generator. The size of the gaps
  will not. My judgment is that the GLM's advantage over simple baselines would be
  roughly half of what is measured here on real data. That is an opinion, not a
  result.
- **The decision metric calibrates each model in-sample.** That is optimistic for
  every model equally. It makes the comparison fair, but absolute stock numbers
  would be higher in practice.
- **Four drop episodes** underlie the drop-lag figures. They show the pattern, but
  not a precise delay.
- **Two years of data.** Annual seasonality has at most two cycles to learn from,
  and the holdout months are the calmest part of the year.
- **Sample sizes.** 1,991 forecasts, but only 25 origins, which are not
  independent. This is why the paired bootstrap resamples origins.

## 9. Reproducing

```bash
pip install -e ".[research]"
python -m pharmacy_inventory.evaluate --models glm legacy weekday56 flat28 oracle sarima ets mixed
cd experiments
python run_alternatives.py        # about 12 minutes
python run_pooling.py             # about 10 minutes
python analyze_decisions.py       # seconds; writes outputs/assessment/decision_table.csv
python analyze_diagnostics.py glm
python analyze_drop_lag.py
python analyze_history_length.py
python analyze_calibration.py
```

The text output of each script is saved in `outputs/assessment/`.
