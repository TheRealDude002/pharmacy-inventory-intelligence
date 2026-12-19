# Validation report - synthetic hospital pharmacy inventory dataset

> This is a synthetic dataset generated for research and evaluation purposes. It does not represent any real hospital, pharmacy, or patient data.

## Validation verdict

ALL CHECKS PASSED.

- 100,917 rows, 2,115 batches, 27 medicines, 3 locations, 5 categories, 2024-01-01 .. 2025-12-31.
- Waste: 134 batches = 6.34% ($196,902).

---
## C.1  Internal consistency (stock identity)

**Batch-level stock identity** `quantity_on_hand(final row) = quantity_received - SUM(quantity_dispensed)` checked on every one of the 2115 batches: **2115/2115 pass exactly** (max |residual| = 0 units).
**Row-to-row identity** `on_hand(t) = on_hand(t-1) + received(t) - dispensed(t)` on consecutive daily rows of the same batch: **97354/97354 row transitions pass exactly** (max |residual| = 0 units). Non-consecutive transitions are the documented missing-record (delayed-entry) gaps.
**Medicine+location daily aggregate identity** `on_hand(t) = on_hand(t-1) + received(t) - dispensed(t) - expiry write-off(t)` checked on 50805 consecutive combo-days present in the data: **48574/48574 pass exactly** (max |residual| = 0). Excluded from the strict check: 2231 combo-days that contain a documented delayed-entry (missing raw record) gap - on those days the affected batch has no row at all, which is exactly the B.5 artifact. The write-off term is the stock that leaves the ledger when a batch expires (its rows end the day before expiry_date), so the identity is exact everywhere else.

**Spot-checked medicine/location combinations (all batches of each shown, not a sample):**
| combination | batches | total received | total dispensed | identity passes | outcome mix | max residual |
|---|---|---|---|---|---|---|
| LOC01 / MED001 | 35 | 86800 | 85530 | 35 | 0 expired, 34 used up, 1 active at end | 0 |
| LOC01 / MED023 | 36 | 16080 | 14739 | 36 | 5 expired, 29 used up, 2 active at end | 0 |
| LOC02 / MED006 | 35 | 46320 | 33808 | 35 | 13 expired, 21 used up, 1 active at end | 0 |
| LOC02 / MED022 | 41 | 10600 | 9828 | 41 | 2 expired, 38 used up, 1 active at end | 0 |
| LOC03 / MED024 | 17 | 14240 | 12455 | 17 | 4 expired, 12 used up, 1 active at end | 0 |
| LOC03 / MED001 | 18 | 63200 | 52281 | 18 | 5 expired, 10 used up, 3 active at end | 0 |


**Raw day-transition examples (actual numbers):**
- `LOC01/MED001` 2024-02-01: on_hand(2024-01-31) 2196 + received 0 - dispensed 152 - write-off 0 = 2044 (observed 2044)
- `LOC01/MED023` 2024-02-07: on_hand(2024-01-31) 0 + received 400 - dispensed 16 - write-off 0 = 384 (observed 384)
- `LOC02/MED006` 2024-01-31: on_hand(2024-01-30) 131 + received 0 - dispensed 131 - write-off 0 = 0 (observed 0)
- `LOC02/MED022` 2024-01-31: on_hand(2024-01-30) 182 + received 0 - dispensed 9 - write-off 0 = 173 (observed 173)
- `LOC03/MED024` 2024-08-01: on_hand(2024-07-31) 262 + received 0 - dispensed 28 - write-off 0 = 234 (observed 234)
- `LOC03/MED001` 2024-07-31: on_hand(2024-07-30) 1495 + received 0 - dispensed 106 - write-off 0 = 1389 (observed 1389)

## C.2  Expiry realism (dating, waste, alert tiers)

**Dating actually generated per therapeutic category (remaining shelf life at delivery):**
| category | batches | min (mo) | p10 (mo) | median (mo) | p90 (mo) | max (mo) | mean (mo) |
|---|---|---|---|---|---|---|---|
| Analgesics | 374 | 18.8 | 23.4 | 30.4 | 37.3 | 46.6 | 30.4 |
| Antibiotics | 602 | 6.0 | 10.1 | 15.2 | 28.2 | 35.9 | 17.1 |
| Cardiovascular | 452 | 21.6 | 25.9 | 31.7 | 37.6 | 47.9 | 31.8 |
| Diabetes | 387 | 10.1 | 14.7 | 18.9 | 30.3 | 37.5 | 21.5 |
| Respiratory | 300 | 16.2 | 21.6 | 26.5 | 32.5 | 41.1 | 26.8 |


Categories differ as designed (antibiotics and insulin short-dated; analgesics/cardiovascular long-dated). Within every category the routine 20% short-dated share and the closeout supply lines stretch the lower tail.

**Batches that expire unused:** 134 of 2115 batches = **6.34%** (intended band 5-15%: met). Units written off: 193,433; waste value: $196,902.07.
| cause (scenario id) | waste batches | % of waste | units | value |
|---|---|---|---|---|
| closeout | 94 | 70.1% | 167,569 | $57,940 |
| W2a | 11 | 8.2% | 10,587 | $6,476 |
| W14a | 5 | 3.7% | 505 | $3,639 |
| W10a | 4 | 3.0% | 699 | $2,004 |
| W5a | 4 | 3.0% | 729 | $7,123 |
| W7a | 4 | 3.0% | 750 | $2,531 |
| W13a | 3 | 2.2% | 1,545 | $140 |
| W12a | 2 | 1.5% | 3,624 | $78,140 |
| W6a | 2 | 1.5% | 564 | $12,284 |
| W4a | 2 | 1.5% | 1,984 | $13,420 |
| routine_short_dated | 1 | 0.7% | 32 | $305 |
| W3a | 1 | 0.7% | 1,974 | $883 |
| I2a | 1 | 0.7% | 2,871 | $12,017 |


Every cause above is an injected, documented mechanism (see README section 'How it was generated'), not random noise; the residual 'routine' share is stochastic tail waste from ordinary variability.

**Waste by therapeutic category:**
| category | batches | expired unused | % of category batches | units | value |
|---|---|---|---|---|---|
| Analgesics | 374 | 31 | 8.3% | 86,532 | $5,222 |
| Antibiotics | 602 | 58 | 9.6% | 67,893 | $47,716 |
| Cardiovascular | 452 | 0 | 0.0% | 0 | $0 |
| Diabetes | 387 | 27 | 7.0% | 27,870 | $98,860 |
| Respiratory | 300 | 18 | 6.0% | 11,138 | $45,104 |


**Days-to-expiry distribution at snapshot dates (all batches with stock on that date):**
- `2024-12-31`: 163 batches in stock - alert tier <=30 days: **9** (26,139 units), 31-60 days: **7**, 61-90 days: **5**, 91-180 days: 25, 181-365 days: 13, >365 days: 104. Write-offs in the prior 30 days: 2 batches / 786 units.
- `2025-03-31`: 173 batches in stock - alert tier <=30 days: **8** (12,143 units), 31-60 days: **12**, 61-90 days: **12**, 91-180 days: 16, 181-365 days: 21, >365 days: 104. Write-offs in the prior 30 days: 9 batches / 12,312 units.
- `2025-06-30`: 164 batches in stock - alert tier <=30 days: **11** (28,498 units), 31-60 days: **8**, 61-90 days: **9**, 91-180 days: 17, 181-365 days: 14, >365 days: 105. Write-offs in the prior 30 days: 9 batches / 4,303 units.

All three alert tiers (0/30, 30/60, 60/90 days) are populated in meaningful numbers at every snapshot, so an expiry-risk model has real positives and negatives near each threshold.

## C.3  Duplicate / impossible dates and values

- Duplicate (batch_id, date) rows: **0** (OK).
- Batches with expiry_date on/before their arrival (first recorded) date: **0** (minimum margin across all 2115 batches: 21 days). OK
- Negative quantity_dispensed rows: **115** (0.11% of rows), all flagged `stock_correction` (returns/found stock booked as negative dispensing): unflagged negatives = **0**. OK
- Negative quantity_on_hand rows: **0**. OK
- quantity_received is positive on exactly the first row of each batch and zero afterwards: violations = **0** (OK).
- Label recipe (derivable from the CSV alone): a batch is `expired_unused` iff its last row has quantity_on_hand > 0 and its last row is not the final dataset date; `used_up` iff it ends with 0; else `active_at_dataset_end`. Recipe vs generator ground truth: **2115/2115 batches agree** (100.00%).

## C.2b  Deliberate cross-location imbalance (known cases)

For every deliberately built imbalance case, the same medicine at the same dates is shown for both locations: stock on hand in units and in **days of stock** (on_hand / mean dispensed over the prior 14 days). These are the known cases a cross-location transfer recommendation should find.
| case | medicine | date | location | role | on_hand (units) | days of stock |
|---|---|---|---|---|---|---|
| I1 | MED001 | 2024-11-02 | LOC01 | overstocked side | 9838 | 109.2 |
| I1 | MED001 | 2024-11-02 | LOC02 | low-stock side | 0 | 0.0 |
| I1 | MED001 | 2024-11-07 | LOC01 | overstocked side | 11742 | 129.4 |
| I1 | MED001 | 2024-11-07 | LOC02 | low-stock side | 0 | 0.0 |
| I1 | MED001 | 2024-12-15 | LOC01 | overstocked side | 16478 | 101.3 |
| I1 | MED001 | 2024-12-15 | LOC02 | low-stock side | 0 | 0.0 |
| I2 | MED024 | 2025-02-24 | LOC02 | overstocked side | 746 | 32.7 |
| I2 | MED024 | 2025-02-24 | LOC03 | low-stock side | 0 | 0.0 |
| I2 | MED024 | 2025-02-28 | LOC02 | overstocked side | 621 | 26.5 |
| I2 | MED024 | 2025-02-28 | LOC03 | low-stock side | 0 | 0.0 |
| I2 | MED024 | 2025-03-01 | LOC02 | overstocked side | 603 | 25.7 |
| I2 | MED024 | 2025-03-01 | LOC03 | low-stock side | 0 | 0.0 |
| I3 | MED022 | 2025-03-29 | LOC01 | overstocked side | 4333 | 612.7 |
| I3 | MED022 | 2025-03-29 | LOC03 | low-stock side | 0 | 0.0 |
| I3 | MED022 | 2025-03-31 | LOC01 | overstocked side | 4322 | 623.8 |
| I3 | MED022 | 2025-03-31 | LOC03 | low-stock side | 0 | 0.0 |
| I3 | MED022 | 2025-04-11 | LOC01 | overstocked side | 4227 | 563.6 |
| I3 | MED022 | 2025-04-11 | LOC03 | low-stock side | 0 | 0.0 |
| I4 | MED020 | 2025-07-30 | LOC01 | overstocked side | 9401 | 73.5 |
| I4 | MED020 | 2025-07-30 | LOC03 | low-stock side | 0 | 0.0 |
| I4 | MED020 | 2025-08-01 | LOC01 | overstocked side | 9119 | 70.5 |
| I4 | MED020 | 2025-08-01 | LOC03 | low-stock side | 0 | 0.0 |
| I4 | MED020 | 2025-08-04 | LOC01 | overstocked side | 8786 | 68.9 |
| I4 | MED020 | 2025-08-04 | LOC03 | low-stock side | 0 | 0.0 |
| I5 | MED027 | 2025-09-13 | LOC02 | overstocked side | 1277 | 69.0 |
| I5 | MED027 | 2025-09-13 | LOC01 | low-stock side | 8 | 0.2 |
| I5 | MED027 | 2025-09-15 | LOC02 | overstocked side | 1240 | 70.3 |
| I5 | MED027 | 2025-09-15 | LOC01 | low-stock side | 0 | 0.0 |
| I5 | MED027 | 2025-09-18 | LOC02 | overstocked side | 1168 | 56.8 |
| I5 | MED027 | 2025-09-18 | LOC01 | low-stock side | 0 | 0.0 |


**Verification:** at every sample date of every case the overstocked side holds at least 3x more days of stock than the low-stock side (floored at 0.2 days) - verified for all 5 cases at all 15 sample dates. 

## B.3  Near-stockout episodes (deliberate, verified)

The deliberately injected near-stockout episodes, measured from the dataset CSV (a combo-day missing from demand_daily.csv means the pharmacy held zero stock of that medicine that day):
| episode | kind | combination | window start | window end | min on-hand (units) | min days of stock | days at zero |
|---|---|---|---|---|---|---|---|
| S1a | late_delivery | LOC03/MED024 | 2025-02-03 | 2025-03-13 | 0 | 0.0 | 9 |
| S2 | late_delivery | LOC02/MED022 | 2024-08-08 | 2024-09-22 | 74 | 5.7 | 0 |
| S4 | late_delivery | LOC01/MED008 | 2024-11-13 | 2024-12-14 | 2778 | 187.0 | 0 |
| S3 | demand_spike | LOC03/MED009 | 2024-12-31 | 2025-01-25 | 475 | 2.6 | 0 |
| S5 | demand_spike | LOC02/MED001 | 2025-01-10 | 2025-02-05 | 0 | 0.0 | 11 |


S1a and S5 reach genuine zero-stock days (9 and 11 days at zero); S3 and S2 are genuine near-stockouts (bottom of 2.6 and 5.7 days of stock - S2 on a cold-chain product during the injected 28-day delay); S4 is intentionally absorbed by the W10a buffer and is documented as such. Together with the ordinary stochastic dips, an early-warning model has real positives to find.

## C.2c  History-length variation across combinations

**first_recorded_date distribution across all 81 medicine+location combinations:**
| first_recorded_date | combinations | history days to 2025-12-31 |
|---|---|---|
| 2024-01-01 | 50 | 731 |
| 2024-04-01 | 1 | 640 |
| 2024-07-01 | 25 | 549 |
| 2024-10-01 | 2 | 457 |
| 2025-01-15 | 1 | 351 |
| 2025-03-01 | 1 | 306 |
| 2025-05-01 | 1 | 245 |


Combinations starting later than the global start date: **31** of 81; they are listed above with their start dates. History length therefore genuinely varies from 245 to 731 days (median 731), including the 2024-07-01 opening of Northgate Teaching Hospital (LOC03) and six staggered formulary additions, so a 'confidence based on history depth' feature has real varying amounts of history to measure.

## B.5  Missing data and noise actually present / C.4 shape

- Missing/delayed dispensing records: the generator drops interior per-batch records with p=0.015 and merges each into the next record of the same batch; **724 rows (0.71% including 9 that also carry a correction) carry the `delayed_entry` flag**; the dropped raw records are visible as 1462 fewer rows than the raw ledger.
- Data-entry rounding errors: **372 rows (0.37%)** flagged `entry_amended` (+/-1-2 units).
- Stock corrections booked as negative dispensing: **124 rows (0.11%)** flagged `stock_correction`.
- Total rows touched by any irregularity: **1.20%** (spec: a few percent, minor).

**Shape:** 100,917 rows x 15 columns in inventory_daily.csv; 2,115 batches in batch_summary.csv; 51,364 combo-days in demand_daily.csv.

**Column list (inventory_daily.csv):** `date`, `location_id`, `location_name`, `medicine_id`, `medicine_name`, `therapeutic_category`, `batch_id`, `expiry_date`, `quantity_received`, `quantity_dispensed`, `quantity_on_hand`, `unit_cost`, `lead_time_days`, `first_recorded_date`, `record_flag`
