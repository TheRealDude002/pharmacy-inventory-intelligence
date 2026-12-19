"""Forecast evaluation: ``python -m pharmacy_inventory.evaluate``.

Runs a rolling-origin backtest (see :mod:`pharmacy_inventory.backtest`) of

* ``glm``          the pooled Poisson GLM forecaster (this package)
* ``legacy``       the original weekday-profile x level x seasonal-lift forecaster
* ``weekday56``    naive: weekday means over the last 56 uncensored days
* ``flat28``       naive: mean of the last 28 uncensored days
* ``oracle``       the generator's structural expected demand (the best any
                   forecaster could do without foreseeing shocks)

and, on request (``--models ... sarima ets mixed``, about 40 minutes more), the
legacy statistical models: SARIMA, Holt-Winters ETS, and the category rule that
uses ETS for antibiotics and SARIMA elsewhere.

and scores them against observed dispensing and, because the data is
synthetic, against the generator's true demand. Also checks the calibration of
the demand quantiles out of sample: the dispersion is fitted on 2024 origins
and its coverage is scored on the 2025 backtest origins.

Writes CSVs to ``outputs/evaluation/``. Takes a few minutes.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd

from . import backtest as B
from . import config
from . import data as D
from . import uncertainty as U

FAST_MODELS = ("glm", "legacy", "weekday56", "flat28", "oracle")
STAT_MODELS = ("sarima", "ets", "mixed")   # legacy statistical models: about 40 minutes
MODELS = FAST_MODELS + STAT_MODELS


def _forecasters(ds, panel, truth, names):
    stat = B.statistical_forecasters(ds) if any(n in STAT_MODELS for n in names) else {}
    makers = {
        "glm": lambda: B.new_forecaster(ds, panel),
        "legacy": lambda: B.legacy_forecaster(ds),
        "weekday56": lambda: B.weekday_profile_forecaster(panel),
        "flat28": lambda: B.flat_forecaster(panel),
        "oracle": lambda: B.oracle_forecaster(truth, "expected_demand_structural"),
        **{n: (lambda n=n: stat[n]) for n in STAT_MODELS},
    }
    return {n: makers[n]() for n in names}


def calibration(ds, panel, truth, glm_rows):
    """Coverage of the demand-quantile layer, with dispersion fitted out of sample."""
    cal = B.run(B.new_forecaster(ds, panel), ds, panel, config.CALIBRATION_ORIGINS, truth=None)
    w = cal.loc[cal["cens_P"] == 0, ["therapeutic_category", "F_P", "A_P"]].rename(
        columns={"F_P": "F", "A_P": "A"})
    w["window_censored_days"] = 0
    c = U.estimate_dispersion(w)
    test = glm_rows.loc[glm_rows["cens_P"] == 0]
    period = B.period_of(test["origin"])
    out = []
    for q in (0.5, 0.8, 0.9, 0.95):
        hit = np.array([r.A_P <= U.nb_quantile(r.F_P, c[r.therapeutic_category], q)
                        for r in test.itertuples()])
        for name, m in [("development", period == "development (Jan-Aug)"),
                        ("holdout", period == "holdout (Sep-Dec)"), ("all", np.ones(len(hit), bool))]:
            out.append(dict(nominal=q, period=name, coverage=float(hit[m].mean()), n=int(m.sum())))
    disp = pd.DataFrame([dict(group=k, dispersion_c=v) for k, v in c.items()])
    return pd.DataFrame(out), disp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=list(FAST_MODELS), choices=MODELS,
                    help="default: the five fast models. Add sarima ets mixed for the legacy "
                         "statistical models (about 40 minutes more)")
    ap.add_argument("--skip-calibration", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="keep the stored results of models not listed (re-run one model without redoing the rest)")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    out = config.EVALUATION_DIR
    out.mkdir(parents=True, exist_ok=True)
    ds = D.load()
    panel = D.observed_panel(ds)
    truth = D.load_ground_truth()
    print(f"{len(ds.combos)} combos; {panel['censored'].mean():.1%} of combo-days censored")

    rows = []
    for name, fn in _forecasters(ds, panel, truth, args.models).items():
        t = time.time()
        rows.append(B.run(fn, ds, panel, config.BACKTEST_ORIGINS, truth=truth, label=name))
        print(f"  {name:10s} {time.time() - t:5.0f}s", flush=True)
    R = pd.concat(rows, ignore_index=True)
    stored = out / "backtest_rows.csv"
    if args.merge and stored.exists():
        prev = pd.read_csv(stored, parse_dates=["origin"])
        R = pd.concat([prev[~prev["model"].isin(args.models)], R], ignore_index=True)
    R.to_csv(out / "backtest_rows.csv", index=False, lineterminator="\n")

    summary = B.summary_table(R)
    summary.to_csv(out / "summary_by_period.csv", index=False, lineterminator="\n")
    B.grouped_table(R, ["therapeutic_category"]).to_csv(
        out / "summary_by_category.csv", index=False, lineterminator="\n")
    B.grouped_table(R, ["location_id", "medicine_id"]).to_csv(
        out / "summary_by_combo.csv", index=False, lineterminator="\n")
    B.grouped_table(R, ["origin"]).to_csv(
        out / "summary_by_origin.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 200)
    print(summary.loc[summary["period"] == "all origins"].round(1).to_string(index=False))

    if "glm" in args.models and not args.skip_calibration:
        cov, disp = calibration(ds, panel, truth, R.loc[R["model"] == "glm"])
        cov.to_csv(out / "calibration_coverage.csv", index=False, lineterminator="\n")
        disp.to_csv(out / "calibration_dispersion.csv", index=False, lineterminator="\n")
        print(cov.loc[cov["period"] == "all"].round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
