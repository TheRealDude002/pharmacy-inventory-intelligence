# Model versions

The forecaster has had three versions. This page says what changed between
them and what each change was worth, using the same backtest
([`evaluation.md`](evaluation.md)) and simulator ([`simulation.md`](simulation.md))
for all three. Numbers are **measured** unless marked otherwise. Code:
[`experiments/compare_versions.py`](../experiments/compare_versions.py);
results: `outputs/assessment/compare_versions.csv` and
`outputs/simulation/summary.csv`.

| Version | What it is |
|---|---|
| v1 | The first published model: pooled-across-sites Poisson GLM, no category pooling, no fast level-change test |
| v2 | v1 plus category pooling |
| v3 | v2 plus the fast level-change test (**current default**) |

## Backtest error (weighted absolute % error, 25 origins)

| Slice | v1 | v2 | v3 |
|---|---|---|---|
| All | 4.58 | 4.56 | 4.47 |
| Development | 5.18 | 5.05 | 5.01 |
| Holdout (Sep-Dec 2025) | 3.16 | 3.38 | 3.19 |
| Pairs in a demand-drop episode | 25.01 | 24.95 | 19.80 |
| All other pairs | 4.17 | 4.14 | 4.16 |

Paired bootstrap intervals for the differences (percentage points):

- **v2 to v3, drop-episode pairs: -5.14 (-9.97 to -1.29).** The only clearly
  significant gain in the table.
- v1 to v2, all: -0.02 (-0.18 to +0.11). Not distinguishable from zero.
- v2 to v3, all: -0.08 (-0.19 to 0.00). Borderline.
- v1 to v2, holdout: **+0.22 (+0.13 to +0.32). Worse**, and the interval excludes zero.
- v1 to v3, other pairs: 0.00 (-0.15 to +0.13). The fast test costs nothing outside drops.

## What each change did

**Category pooling (v1 to v2) is neutral on the original world, and a small gain on fresh ones.**
It helps Diabetes, Respiratory and Cardiovascular and hurts Analgesics (v1 to v3 by
category: Diabetes 4.75 to 3.93, Respiratory 8.77 to 8.28, Cardiovascular 3.01 to
2.72, Analgesics 3.22 to 3.68, Antibiotics unchanged at 6.93). On the original
world it is worse on the holdout. See [pooling strength](#pooling-strength) below.

**The fast level-change test (v2 to v3) is the real gain.** After demand
drops sharply, the old model forecast far too high for a month or two. The fast
test notices in about a week. Drop-episode error falls from 25.0% to 19.8%.

Of the 1,991 forecasts, v3 changes all of them relative to v1: 1,129 get better
and 862 get worse. Net absolute error falls 2.3% (gains -12.8%, losses +10.4%).
So the change is a trade, not a free win, and the net is modest.

## Simulated stock terms (one 78-pair world, new order-up-to policy)

| Arm | Stock-out days | Pairs ever out | Stock held |
|---|---|---|---|
| v1 (`glm_v1_new`) | 112 | 19 | 76,368 |
| v2 (`glm_new`) | 105 | 18 | 76,941 |
| v3 (`glm_fast_new`) | 65 | 18 | 77,203 |

v3 versus v1: stock-out days 112 to 65 for about 1% more stock. Paired
intervals for v3 minus v1: stock-out rate -0.22 points (-0.49 to -0.02), lost
sales -5,770 (-16,724 to -174), stock held +834 (+224 to +1,760). The gain was
repeated on two fresh worlds (seeds 101 and 202), see
[`simulation.md`](simulation.md).

## Caveats

- **Waste could not be compared between versions.** Simulated waste is identical
  across arms in the default run (120,989). Under an 80% demand collapse the first
  model and the current one waste exactly the same ($121,442), so waste does not
  separate v1 from v3 either; the difference between them is in stock-outs (see
  [`simulation.md`](simulation.md#stress-scenarios-for-waste)).
- **A new persistent rise still takes 6 to 8 weeks to detect.** The fast test
  helps with drops, not rises (a sustained-rise variant was tested and left off).
- **The holdout was not used for tuning.** The v2 holdout regression is reported
  as found, not tuned away.
- All of this is on synthetic data. Treat the figures as comparisons between
  versions, not as expected real-world accuracy.

## Pooling strength

Tested on two fresh worlds (seeds 101 and 202, generated after the model was
built, nothing tuned on them), all with the fast level-change test on. Backtest
error (weighted absolute %). The default is 5000.

| Seed | Slice | No pooling | 1000 | 5000 (default) |
|---|---|---|---|---|
| 101 | All | 6.98 | 6.96 | 6.87 |
| 101 | Development | 8.36 | 8.33 | 8.18 |
| 101 | Holdout | 3.68 | 3.70 | 3.75 |
| 202 | All | 6.01 | 5.83 | 5.78 |
| 202 | Development | 6.66 | 6.38 | 6.28 |
| 202 | Holdout | 4.47 | 4.51 | 4.58 |

- Overall error falls with strength in both worlds (0.11 and 0.23 points at 5000),
  so 5000 is the best of the three tested. I did not test higher values, and the
  gain was still growing, so a higher one might do better.
- The holdout gets slightly **worse** with pooling in both worlds (+0.07 and
  +0.11), the same direction as the original world (+0.22). Three worlds agreeing
  suggests the Sep-Dec period behaves differently; I have not diagnosed why.
- No bootstrap intervals were computed for these two worlds, so the gains are
  consistent in direction but not shown to be significant.
- Verdict: a small overall gain with a small, consistent holdout cost. Kept on.

## Open

Strengths above 5000 are untested. Why the holdout period is consistently
worse with pooling is undiagnosed.
