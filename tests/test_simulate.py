import numpy as np
import pandas as pd
import pytest

from pharmacy_inventory import config
from pharmacy_inventory import simulate as S

T = pd.Timestamp


def _combo(batches, pipeline=()):
    return S.Combo(("L", "M"), lead=5, pack=10, dating_plan=60, unit_cost=1.0, category="Analgesics",
                   batches=batches, pipeline=pipeline)


def test_fefo_serves_earliest_expiry_first():
    cb = _combo([(T("2025-06-30"), 50.0), (T("2025-06-10"), 30.0)])
    rec, waste, sold, lost = cb.step(T("2025-06-01"), 40.0)
    assert (rec, waste, sold, lost) == (0.0, 0.0, 40.0, 0.0)
    # the 30 of the earlier batch went first, then 10 from the later one
    assert cb.batches == [[T("2025-06-30"), 40.0]]


def test_unmet_demand_is_a_lost_sale():
    cb = _combo([(T("2025-06-30"), 20.0)])
    _, _, sold, lost = cb.step(T("2025-06-01"), 35.0)
    assert (sold, lost) == (20.0, 15.0)
    assert cb.on_hand() == 0.0


def test_batch_is_written_off_on_its_expiry_date():
    cb = _combo([(T("2025-06-05"), 25.0)])
    assert cb.step(T("2025-06-04"), 0.0)[1] == 0.0       # usable until the day before expiry
    _, waste, sold, lost = cb.step(T("2025-06-05"), 10.0)
    assert (waste, sold, lost) == (25.0, 0.0, 10.0)      # gone, so the demand is lost


def test_arrivals_are_received_on_their_day_and_not_before():
    cb = _combo([], pipeline=[(T("2025-06-03"), 100.0, T("2025-09-01"))])
    assert cb.step(T("2025-06-02"), 5.0)[0] == 0.0
    assert cb.on_order() == 100.0
    rec, _, sold, _ = cb.step(T("2025-06-03"), 5.0)
    assert (rec, sold) == (100.0, 5.0)
    assert cb.on_order() == 0.0 and cb.on_hand() == 95.0


def test_stock_is_conserved_over_random_days():
    rng = np.random.default_rng(3)
    cb = _combo([(T("2025-06-20"), 200.0), (T("2025-07-10"), 100.0)],
                [(T("2025-06-12"), 150.0, T("2025-06-25"))])
    start = cb.on_hand() + cb.on_order()
    tot = dict(sold=0.0, waste=0.0)
    for d in pd.date_range("2025-06-01", "2025-07-31"):
        _, w, s, _ = cb.step(d, float(rng.integers(0, 30)))
        tot["sold"] += s
        tot["waste"] += w
    assert start == pytest.approx(tot["sold"] + tot["waste"] + cb.on_hand() + cb.on_order())


@pytest.mark.slow
def test_short_run_conserves_stock_and_shares_demand(monkeypatch):
    from pharmacy_inventory import data as D
    monkeypatch.setattr(config, "SIM_END", config.SIM_START + pd.Timedelta(days=20))
    ds, truth = D.load(), D.load_ground_truth()
    panel = D.observed_panel(ds)
    a = S.simulate(ds, truth, panel, S.Arm("flat28", "new"))
    b = S.simulate(ds, truth, panel, S.Arm("flat28", "legacy"))
    assert len(a) == 78 * 21 and len(b) == len(a)
    assert np.allclose(a["demand"], b["demand"])                       # same world for both arms
    assert (a["sold"] + a["lost"]).sub(a["demand"]).abs().max() < 1e-6  # every unit is sold or lost
    assert (a["on_hand"] >= -1e-9).all() and (a["ordered"] >= 0).all()
    again = S.simulate(ds, truth, panel, S.Arm("flat28", "new"))
    assert a.equals(again)                                              # deterministic
