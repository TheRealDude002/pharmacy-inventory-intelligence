# Dataset

The data is **synthetic**. It is produced by `pharmacy_inventory/generator/generate.py`
from a fixed seed and describes no real hospital, pharmacy or patient. It exists
because real dispensing ledgers are rarely shareable, and because a synthetic
ledger can be paired with the true demand behind it, which makes forecasts
measurable against the truth and not only against noisy observations.

## Contents

| Dimension | Value |
| --- | --- |
| Period | 2024-01-01 to 2025-12-31 (731 days) |
| Sites | 3 hospitals: City General (`LOC01`), Riverside District (`LOC02`), Northgate Teaching (`LOC03`, pharmacy opens 2024-07-01) |
| Medicines | 27 (`MED001` to `MED027`) in 5 therapeutic categories: antibiotics 8, analgesics 5, cardiovascular 6, diabetes 4, respiratory 4 |
| Site-medicine pairs | 81, with staggered start dates (new formulary additions) |
| Ledger | 100,917 rows, 2,115 batches |
| Batch outcomes | 1,833 used up, 148 still active at the end, 134 expired unused (6.3%, about $197k) |

## Files

### `data/inventory_daily.csv`: batch-level daily ledger

One row per batch per day while the batch holds stock.

| Column | Meaning |
| --- | --- |
| `date` | ledger date |
| `location_id`, `location_name` | site |
| `medicine_id`, `medicine_name`, `therapeutic_category` | medicine |
| `batch_id` | one receipt of one medicine at one site |
| `expiry_date` | batch expiry |
| `quantity_received` | units received (positive on a batch's first row only) |
| `quantity_dispensed` | units dispensed that day (negative rows are flagged stock corrections) |
| `quantity_on_hand` | units on hand at end of day |
| `unit_cost` | cost per unit, USD |
| `lead_time_days` | supplier lead time for this medicine at this site |
| `first_recorded_date` | first date the site-medicine pair appears |
| `record_flag` | `normal`, `delayed_entry`, `entry_amended`, `stock_correction` |

### `data/batch_summary.csv`: one row per batch

Arrival and expiry dates, shelf life and the fraction of it remaining at
delivery (`dating_fraction`), quantities received and dispensed, final on-hand,
`status` (`used_up`, `expired_unused`, `active_at_dataset_end`), expired units and
value, `scenario_tags` naming the injected cause, if any.

### `data/demand_daily.csv`: site-medicine-day aggregate

Total received, dispensed and on-hand across batches, and the number of active
batches. A site-medicine day with no row means no stock was held. The
forecaster relies on this to find censored days.

### `data/ground_truth/`: scoring only

| File | Contents |
| --- | --- |
| `ground_truth_daily.csv.gz` | per site-medicine day: `expected_demand` (the generator's intensity), `expected_demand_structural` (the same without outbreak and spike shocks), `true_demand` (the sampled demand), `unmet_demand`, and the outbreak, drop and spike factors |
| `truth.json` | the seed, scenario list, waste causes, snapshots and batch labels |

The forecaster, policy and expiry code never read these files. Only
`evaluate.py` and `backtest.py` do, to score models.

## How demand is generated

For each site-medicine pair, expected daily demand is

```
base rate x site scale x seasonal curve x weekday profile x growth trend
          x outbreak factor x scenario factors
```

and the day's true demand is a Poisson draw around it.

- **Seasonal curves:** `winter` (antibiotics and analgesics peak in winter),
  `bimodal` (respiratory peaks in spring and autumn) or `flat`, each with an
  amplitude per medicine.
- **Weekday profiles:** outpatient medicines drop to 60% on Saturday and 45% on
  Sunday, ward medicines to 85% and 78%, clinical (IV) medicines to 92% and 88%.
- **Growth:** cardiovascular and diabetes medicines grow 12% to 26% over the two
  years, the others 6% to 14%.
- **Outbreaks:** random multi-day demand bumps per winter, more common for
  seasonal medicines.

Dispensing is then the lesser of true demand and available stock. Orders are
placed by a simulated pharmacy using a reorder rule, with lead times of 7 to 21
days (one in ten orders arrives 1 to 4 days late).

## Injected episodes

Each scenario has an ID, a time window, a documented cause, and is tagged on the
affected batches.

| IDs | Kind | Examples |
| --- | --- | --- |
| `W1` to `W14` | Waste episodes | par level set from a double-counted flu season; tender quantity entered in pieces instead of packs; short-dated discounted lots; demand drop after a bulk buy; over-ordering ahead of an expected outbreak |
| `S1` to `S5` | Near-stock-outs | late deliveries of 14 to 28 days; demand spikes of 1.8x to 2.2x |
| `I1` to `I5` | Cross-site imbalance | one site holding roughly 25 to 620 days of stock while another sits at zero, at the same time |
| `H1` to `H6` | Staggered history | formulary additions between April 2024 and May 2025 give some pairs only 8 to 21 months of history |
| closeout lines | Chronic near-expiry supply | a discount distributor supplies lots with 20% to 35% of shelf life left, which accounts for 70% of expired batches |

Every cause is a mechanism in the code. None is random noise.

## Recording noise

| Imperfection | Rate |
| --- | --- |
| Missing daily record, merged into the next record and flagged `delayed_entry` | about 1.5% of batch-days |
| Small rounding error (`entry_amended`) | about 0.7% of rows |
| Stock correction (negative dispensing, `stock_correction`) | about 0.25% of rows |

Because of the missing records, on-hand is reconstructed as `received - cumulative
dispensed` in `data.batch_on_hand`, which is exact regardless of dropped rows.

## Validation

`python -m pharmacy_inventory.generator.validate` reads the CSVs independently of
the generator and writes `data/VALIDATION_REPORT.md`. It covers:

- **Stock identities.** Batch-level and day-to-day, exact for every batch and
  every consecutive transition outside documented missing-record gaps.
- **Expiry realism.** Dating by category, the share of batches wasted (6.3%, inside
  the intended 5% to 15% band), and waste by cause.
- **Impossible values.** No duplicate batch-days, no batch expiring before it
  arrives, no negative stock, and every negative dispensing row flagged.
- **Known cases.** At every sample date of every imbalance case the overstocked
  site holds at least three times the days of stock of the short site. Near-stock-out
  episodes are measured and reported: two reach zero stock, and one is
  deliberately absorbed by buffer stock.
- **History length.** Distribution across pairs, to match the staggered starts.
- **Noise.** Rates of missing, amended and corrected records against targets.

`tests/test_generator.py` additionally regenerates the data and asserts it equals
the shipped files, so the dataset and the code cannot drift apart.

## Using real data

The forecasting, uncertainty, policy and expiry modules need only three
ingredients that a pharmacy information system normally holds: a dispensing
ledger by medicine, site and day, a receipt ledger with expiry dates, and lead
times. To use them, supply tables in the three CSV schemas above, make sure days
with no stock are recorded as missing or zero on-hand so censoring is detected,
and set `AS_OF` and the backtest origins in `config.py`. The ground-truth file is
not needed except for scoring.
