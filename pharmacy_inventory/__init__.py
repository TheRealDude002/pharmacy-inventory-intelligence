"""Hospital pharmacy inventory intelligence.

Modules
-------
config       paths, dates and tuned parameters
data         loading, the censoring-aware observation panel, batch state
forecast     pooled Poisson GLM demand forecaster (surge-robust, level-shift aware)
uncertainty  forecast-error calibration and demand quantiles
policy       order-up-to reorder policy (service-level, expiry-aware) and the legacy rule
expiry       probabilistic FEFO projection: which stock will expire unused
backtest     rolling-origin forecast evaluation and baselines
evaluate     ``python -m pharmacy_inventory.evaluate``: writes outputs/evaluation/
generator    synthetic dataset generator and its validation suite
legacy       the original pipeline and SARIMA/ETS models, kept as baselines
"""
