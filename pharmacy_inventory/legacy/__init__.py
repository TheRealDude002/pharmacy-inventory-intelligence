"""Legacy (pre-rebuild) pharmacy models, kept as comparison baselines.

* ``pharma_lib`` / ``run_pipeline``: the original seven-feature pipeline. Its
  outputs are archived in ``outputs/legacy/``. Its forecaster (weekday profile
  x winsorised recent level x last-year seasonal lift) and its reorder rule
  (reorder point = 1.2 x rate x lead time) are the baselines in
  ``outputs/evaluation/``.
* ``forecast_sarima`` / ``forecast_ets`` / ``forecast_mixed``: a SARIMA /
  Holt-Winters category rule that was developed alongside the original
  pipeline. It did not produce the archived outputs. It is benchmarked in the
  evaluation on request (``--models sarima ets mixed``, about 40 minutes).

Nothing in the main package depends on these modules except the evaluation.
"""
