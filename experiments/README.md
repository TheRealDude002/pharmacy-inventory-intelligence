# Experiments

Research scripts behind [`docs/model-assessment.md`](../docs/model-assessment.md).
They are not part of the installed package. Run them from this folder after
`pip install -e ".[research]"` (adds statsmodels, scikit-learn and LightGBM).

| Script | What it does | Time |
| --- | --- | --- |
| `alternatives.py` | The alternative forecasters: pooled GBM (LightGBM, Poisson), seasonal-naive 364, TSB intermittent demand, per-series GLM, GLM without censoring handling, hierarchical partial pooling, blends | library |
| `run_alternatives.py` | Backtests 20 variants (ablations of the GLM, alternatives, blends) over the 25 origins and writes the rows and a daily error table | about 12 min |
| `run_pooling.py` | Hierarchical partial pooling across a therapeutic category, plus the short-history stress test | about 10 min |
| `analyze_decisions.py` | Converts forecast error into stock: excess stock needed for 95% service per model, with a paired bootstrap over origins | seconds |
| `analyze_diagnostics.py` | Where the GLM is right and wrong: horizon, regime, volume, history length, category, month, error decomposition | seconds |
| `analyze_drop_lag.py` | How fast forecasts react to a sustained demand drop | seconds |
| `analyze_history_length.py` | Re-fits with the training window cut to 365, 300 and 250 days | about 3 min |
| `analyze_calibration.py` | Negative-binomial quantiles against an empirical ratio calibration | seconds |
| `level_change_bench.py` | Injects drops, rises, temporary drops and no-change controls into ordinary series and scores forecasts at set points after the change, per detection variant | about 5 min |
| `run_level_detection.py` | Full 25-origin backtest of the level-change detection variants | about 5 min |
| `analyze_simulation.py` | Summary and paired bootstrap of the inventory simulation (`python -m pharmacy_inventory.simulate` produces its input); pass an arm name to compare against it | seconds |
| `analyze_simulation_detail.py`, `analyze_simulation_causes.py` | Where simulated lost sales and waste come from | seconds |
| `run_seed_check.py` | Generates fresh worlds with other seeds and repeats the backtest and simulation on them, with the fast level-change test off and on (about 15 min and 40 MB per world) | about 30 min |
| `make_evaluation_doc.py` | Rebuilds `docs/evaluation.md` from `outputs/evaluation/*.csv` | seconds |

Order: `run_alternatives.py`, `run_pooling.py`, then the `analyze_*` scripts.
The SARIMA, ETS and mixed-rule rows come from
`python -m pharmacy_inventory.evaluate --models glm legacy weekday56 flat28 oracle sarima ets mixed`.

Intermediate pickles and the text output of each script are written to
`outputs/assessment/`. The pickles are not tracked.
