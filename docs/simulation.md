# Inventory simulation

Forecast accuracy is a proxy. This simulation measures what a pharmacy cares
about: how often medicine is on the shelf when needed, how much stock that takes,
and how much expires. It replays 78 site-medicine pairs day by day from
2025-03-01 to 2025-12-31 under each ordering approach and compares the outcomes.
Code: [`pharmacy_inventory/simulate.py`](../pharmacy_inventory/simulate.py).
Analysis scripts and raw outputs: [`experiments/`](../experiments) and
`outputs/simulation/`.

## What is simulated

- **Demand** each day is the generator's realised demand, the amount that would
  have been dispensed with unlimited stock. Every arm faces the same demand, the
  same supplier delays (10% of orders arrive 1 to 4 days late) and the same shelf
  lives, so differences come from the ordering approach alone.
- **Start state** is the stock actually on the shelf the day before the start,
  plus orders already in transit. All arms start identically.
- **Each day** deliveries arrive, batches that reach their expiry date are written
  off, and demand is served first-expiry-first-out. Demand that cannot be served
  is a lost sale (no back-orders). Then each pair may place an order, which
  arrives after its lead time.
- **Forecasts are refitted weekly on the history the arm itself produced.** A day
  that ends with no stock counts as censored, as in the real data, so an approach
  that stocks out also degrades its own future forecasts.
- **Safety-stock dispersion** is fitted on 2024 origins only.
- **Metrics** exclude the first 28 days (the longest lead time is 22 days). The
  sample is 78 pairs over 278 days.
- **Left out:** three pairs introduced in 2025 that have under 90 days of history
  at the start (cold-start stocking is a separate question).

## Results

| Arm | Fill rate | Stock-out days | Stock-out days (count) | Pairs ever out of stock | Average stock value | Lost-sales value | Lost-sales value without the costliest pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rule (legacy forecaster, legacy ordering) | 98.05% | 2.80% | 607 | 75 of 78 | $69,913 | $25,897 | $10,059 |
| New forecaster, original ordering rule | 98.54% | 1.89% | 409 | 70 of 78 | $69,803 | $14,045 | $6,136 |
| Original forecaster, new ordering policy | 99.52% | 0.71% | 155 | 28 of 78 | $77,598 | $13,903 | $1,869 |
| **New system** (GLM forecaster + order-up-to policy, 95%), before fast level-change detection | 99.70% | 0.48% | 105 | 18 of 78 | $76,941 | $8,116 | $1,062 |
| **New system with fast level-change detection** | 99.80% | 0.30% | 65 | 18 of 78 | $77,203 | $3,444 | $729 |
| New system, 90% target | 99.60% | 0.65% | 140 | 35 of 78 | $73,871 | $9,090 | $2,057 |
| New system, 99% target | 99.81% | 0.33% | 72 | 3 of 78 | $82,999 | $5,874 | $680 |
| New system without expiry awareness | 99.54% | 0.65% | 140 | 19 of 78 | $76,772 | $9,726 | $2,672 |
| Weekday mean (56 d) + new policy | 99.65% | 0.53% | 115 | 22 of 78 | $78,056 | $6,778 | $1,263 |
| Flat mean (28 d) + new policy | 99.75% | 0.37% | 81 | 19 of 78 | $77,982 | $4,803 | $1,190 |
| True structural demand + new policy (bound) | 99.95% | 0.10% | 21 | 14 of 78 | $77,887 | $136 | $136 |

"Fill rate" is units served as a share of units demanded. "Stock-out days" is the
share of pair-days on which any demand went unmet. Stock values use unit cost.

### Against the original rule

Differences from the original rule, with a 95% interval from a bootstrap over the
78 pairs (arms share demand, so the comparison is paired).

| Arm | Fill rate (points) | Stock-out days (points) | Average stock value (USD) |
| --- | ---: | ---: | ---: |
| New forecaster, original ordering rule | +0.49 [+0.23, +0.78] | -0.91 [-1.31, -0.56] | -110 [-899, +787] |
| Original forecaster, new ordering policy | +1.47 [+1.08, +1.89] | -2.08 [-2.49, -1.69] | +7,685 [+5,142, +10,428] |
| **New system** (GLM forecaster + order-up-to policy, 95%), before fast level-change detection | +1.64 [+1.26, +2.06] | -2.32 [-2.75, -1.89] | +7,028 [+4,598, +9,699] |
| **New system with fast level-change detection** | +1.75 [+1.31, +2.27] | -2.50 [-3.11, -1.98] | +7,290 [+4,656, +10,323] |
| New system, 90% target | +1.54 [+1.17, +1.96] | -2.15 [-2.61, -1.72] | +3,958 [+2,568, +5,564] |
| New system, 99% target | +1.75 [+1.34, +2.21] | -2.47 [-2.95, -2.02] | +13,087 [+8,542, +18,005] |
| New system without expiry awareness | +1.49 [+1.15, +1.87] | -2.15 [-2.55, -1.78] | +6,859 [+4,508, +9,478] |
| Weekday mean (56 d) + new policy | +1.59 [+1.23, +1.99] | -2.27 [-2.72, -1.85] | +8,144 [+5,320, +11,194] |
| Flat mean (28 d) + new policy | +1.70 [+1.28, +2.21] | -2.43 [-2.99, -1.93] | +8,070 [+5,145, +11,356] |
| True structural demand + new policy (bound) | +1.90 [+1.37, +2.55] | -2.70 [-3.50, -2.05] | +7,975 [+4,766, +11,956] |

### Against the new system

| Arm | Fill rate (points) | Stock-out days (points) | Average stock value (USD) |
| --- | ---: | ---: | ---: |
| Original rule (legacy forecaster, legacy ordering) | -1.64 [-2.06, -1.26] | +2.32 [+1.89, +2.75] | -7,028 [-9,699, -4,598] |
| New forecaster, original ordering rule | -1.16 [-1.47, -0.87] | +1.40 [+1.12, +1.70] | -7,138 [-9,660, -4,781] |
| Original forecaster, new ordering policy | -0.17 [-0.30, -0.07] | +0.23 [+0.07, +0.43] | +657 [-352, +1,582] |
| New system, 90% target | -0.10 [-0.16, -0.04] | +0.16 [+0.08, +0.25] | -3,070 [-4,247, -1,991] |
| New system, 99% target | +0.11 [+0.05, +0.19] | -0.15 [-0.24, -0.08] | +6,059 [+3,926, +8,341] |
| New system without expiry awareness | -0.16 [-0.42, +0.00] | +0.16 [+0.00, +0.39] | -169 [-353, -33] |
| Weekday mean (56 d) + new policy | -0.05 [-0.10, -0.01] | +0.05 [-0.03, +0.11] | +1,116 [+563, +1,765] |
| Flat mean (28 d) + new policy | +0.06 [-0.05, +0.23] | -0.11 [-0.31, +0.04] | +1,042 [+373, +1,905] |
| True structural demand + new policy (bound) | +0.26 [+0.04, +0.62] | -0.39 [-0.87, -0.03] | +947 [-83, +2,853] |

## What it shows

1. **The new system serves the shelf much better, for about 10% more stock.**
   Fill rate rises from 98.0% to 99.7%, and stock-out days fall
   from 607 to 105 (83% fewer). The original
   rule left 75 of 78 pairs out of stock at least once, the new system 18. The
   price is +7,028 [+4,598, +9,699] of average stock value, which
   is 10% more.
2. **Most of that gain comes from the ordering policy, not the forecaster.**
   The new ordering policy on the original forecaster removes 74% of stock-out
   days (607 to 155) and
   needs about as much extra stock as the full system. The new forecaster on the
   original rule removes 33% (409 days)
   at no extra stock. The policy sizes safety stock to demand uncertainty instead
   of a flat 20%, and counts only stock that will be used before it expires.
3. **The GLM adds a modest further gain, not a large one.** On top of the new
   policy it cuts stock-out days from 155
   to 105 (32%) at similar stock. Against a flat 28-day average
   or a weekday average run with the same policy, it holds about 1.4% *less* stock
   at a fill rate within about 0.1 points of the GLM's. This
   matches the backtest finding that the forecaster's accuracy advantage barely
   shows over a lead-time window. The GLM's value is more for the 30-day expiry
   projection and for series that need seasonality than for reorder decisions.
4. **The service target works as a dial.** At 90%, 95% and 99%, stock-out days are
   140, 105 and
   72, and average stock is
   $73,871, $76,941 and
   $82,999. Moving from 95% to 99% costs
   8% more stock for 31% fewer
   stock-out days.
5. **What remains is forecast error, and mostly around demand level changes.**
   Given the true structural demand, the same policy has only
   21 stock-out days, against 105
   for the GLM. So the GLM's stock-outs are not unavoidable shocks: the 95% safety
   stock absorbs outbreaks and spikes, and only 7% of the GLM's lost-sales value
   falls within 30 days of one. 75% falls within 45 days of a sudden change in a
   pair's demand level (a drop beginning or ending), which covers 1% of days.
   That is the weakness the backtest found in the first month after a demand
   drop, now measured as lost sales. It is the top target for improvement.

## Fast level-change detection

The simulation pointed to demand level changes as the main remaining cause of
stock-outs, so the forecaster gained a fast test for them (see
[`methodology.md`](methodology.md)). Run as an extra arm (`glm_fast_new`):

- Stock-out days fall from 105 to 65 (38% fewer). With the true structural demand
  the same policy has 21, so the change closes about half of the gap.
- Lost-sales value falls from $8,116 to $3,444, mostly the insulin pair
  ($7,054 to $2,715).
- Average stock rises by $262 (0.3%).
- Against the system without it, the paired intervals touch zero: fill rate
  +0.11 points (0.00 to +0.29), stock-out days -0.18 points (-0.42 to 0.00),
  stock +$262 (-$12 to +$798). The gain comes from three real recovery episodes,
  so the simulation alone is suggestive. The backtest and the controlled bench
  ([`model-assessment.md`](model-assessment.md), section 4.2) have far more
  episodes and agree.

The result was repeated on two other generated worlds (seeds 101 and 202): stock-out
days fell from 147 to 110 and from 117 to 76, with stock held unchanged. The table is
in [`model-assessment.md`](model-assessment.md), section 4.2.

The other rows of this document use the forecaster as it was before this change.
`ARMS["glm"]` stays pinned to that configuration so the stored results remain
reproducible.

## What it does not show

- **Waste could not be compared in the default run.** Waste is identical in every
  arm (about $120,989, except $57 in two arms), month by month. All of it comes
  from stock that was already on the shelf or in transit at the start, mostly
  expiring in April and June. Stock ordered during the simulation did not expire
  under any approach, because every approach turns its stock over in a few weeks
  (median cover 7.6 days, 90th percentile 18). The stress scenarios below add
  some waste, but only a little: see [Stress scenarios](#stress-scenarios-for-waste).
- **Dollar totals rest on one item.** One pair, LOC01 insulin glargine at $21.37
  a pen, accounts for 87% of the new system's lost-sales value and 61% of the
  original rule's. Unit-based measures (fill rate, stock-out days, pairs ever out
  of stock) are the reliable comparison. Without that pair, lost-sales value is
  $1,062 for the new system and $10,059
  for the original rule.

## Stress scenarios for waste

`python -m pharmacy_inventory.simulate --scenario NAME ...` re-runs the arms under
a stress that can make stock expire. Results go to `outputs/simulation/NAME/`; the
default run is unchanged. Every arm faces the same stress (same seed, same pairs).

**Short-dated supply (`short_mix25`): no effect.** A quarter of orders arrive with 60
to 120 days of shelf life (never lengthening a lot that is already shorter).
Waste was identical to the default run (same dollars, same units). With a median
stock cover of 7.6 days, lots of 60 days or more sell long before they expire. The
variants `short_mix10`, `short_mix50` and `short_cap60` (every order capped at 60
days) are defined and tested but were not run: with the same 60 to 120 day range
or a 60 day cap they would be expected to give the same null result (an
expectation, not a measurement). In this synthetic world, 3-month dating does not
cause waste for a pharmacy that turns stock over in about a week.

**Demand collapse (`collapse_80`): small effect.** From 2025-05-01 the demand of 16
of the 78 pairs (a seeded 20%, the same for every arm) falls permanently to 20% of
normal. Starting stock and orders in transit are untouched; each arm only sees the
collapse through its own sales. Waste, in dollars:

| Arm | Default run | Collapse | Extra from the collapse |
|---|---|---|---|
| New system, fast test (`glm_fast_new`) | 120,989 | 121,442 | 453 |
| New system, first model (`glm_v1_new`) | 120,989 | 121,442 | 453 |
| Flat 28-day forecast (`flat28_new`) | 121,046 | 121,499 | 453 |
| New system without expiry awareness (`glm_new_no_expiry`) | 120,989 | 122,829 | 1,840 |
| Original pipeline (`legacy`) | 120,989 | 122,421 | 1,432 |

Paired differences against `glm_fast_new` (95% bootstrap interval over pairs):
without expiry awareness +$1,387 (0 to 4,152); original pipeline +$979 (0 to 2,833);
`glm_v1_new` exactly 0 (0 to 0); `flat28_new` +$57 (0 to 171).

What this does and does not show:
- The collapse adds only about $450 to $1,840 on top of a $121,000 baseline, so
  waste is still dominated by the starting stock. The $453 is the same in the three
  arms that use the new policy, so I read it as waste no policy could avoid (stock
  already ordered or in transit when demand fell); I did not trace it to prove that.
- Expiry-aware ordering cut the extra waste from about $1,840 to $453 in point
  terms, but the interval for that difference starts at zero, so this is
  suggestive, not shown.
- Faster level-change detection (`glm_fast_new` against `glm_v1_new`) made no
  difference to waste here. Its benefit in this simulator is fewer stock-outs.
- One world, one set of 16 pairs, one collapse size. A milder collapse
  (`collapse_50`) is defined and tested but was not run.
- Synthetic data. Waste figures are for comparing arms, not expected real losses.

## How far to trust it

- **Synthetic demand.** The same limitation as the rest of this repository.
- **One simulation draw.** The delays and shelf lives are one seeded draw shared by
  all arms. The intervals above come from resampling pairs, so they do not cover
  variation across draws.
- **The pairs are not independent.** They share seasonal and outbreak shocks, so
  the intervals are probably narrower than they should be.
- **The original rule is replayed, not observed.** It is reproduced from the
  original pipeline (reorder point of lead-time demand plus 20%) and run with
  daily orders and a weekly refit. How a real team applied its recommendations
  would differ.
- **Simplified world.** No budget or storage limits, no substitution between
  medicines, no transfers between sites, no back-orders, and lead times are known.

## Reproducing

```bash
python -m pharmacy_inventory.simulate --jobs 3        # 10 arms, about 30 minutes
python experiments/analyze_simulation.py              # tables against the original rule
python experiments/analyze_simulation.py glm_new      # tables against the new system
python experiments/analyze_simulation_detail.py       # lost sales and waste by cause
python experiments/analyze_simulation_causes.py       # concentration and level changes
python -m pharmacy_inventory.simulate --scenario collapse_80 --jobs 5 --arms glm_fast_new glm_new_no_expiry glm_v1_new legacy flat28_new
PYTHONPATH=. python experiments/analyze_simulation.py glm_fast_new collapse_80   # needs the legacy arm
```
