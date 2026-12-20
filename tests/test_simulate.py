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


# ---------------------------------------------------------------------------
# Short-dated supply scenarios
# ---------------------------------------------------------------------------
def test_none_returns_input_unchanged_and_draws_nothing():
    rng = np.random.default_rng(1)
    state = rng.bit_generator.state
    a = np.array([30, 400, 900])
    out = S.apply_scenario(a, "none", rng)
    assert np.array_equal(out, a) and rng.bit_generator.state == state


def test_cap60_caps_every_lot_and_never_lengthens():
    out = S.apply_scenario(np.array([30, 59, 60, 400, 900]), "short_cap60", np.random.default_rng(1))
    assert out.tolist() == [30, 59, 60, 60, 60]


def test_mix_short_dates_about_the_stated_share():
    out = S.apply_scenario(np.full(20000, 700), "short_mix25", np.random.default_rng(2))
    short = out < 700
    assert abs(short.mean() - 0.25) < 0.02
    assert out[short].min() >= 60 and out[short].max() <= 120
    assert (out[~short] == 700).all()


def test_mix_never_lengthens_naturally_short_lots():
    out = S.apply_scenario(np.full(500, 40), "short_mix50", np.random.default_rng(3))
    assert (out == 40).all()


def test_unknown_scenario_raises():
    with pytest.raises(ValueError):
        S.apply_scenario(np.array([100]), "bogus", np.random.default_rng(0))


@pytest.mark.slow
def test_same_seed_same_lots_and_start_state_untouched():
    from pharmacy_inventory import data as D
    ds = D.load()
    _, c0, d0 = S._build_world(ds, 5)
    _, cn, dn = S._build_world(ds, 5, "none")
    _, c1, d1 = S._build_world(ds, 5, "short_mix25")
    _, c2, d2 = S._build_world(ds, 5, "short_mix25")
    for k in d0:
        assert np.array_equal(d0[k]["dating"], dn[k]["dating"])
        assert np.array_equal(d1[k]["dating"], d2[k]["dating"])
        assert (d1[k]["dating"] <= d0[k]["dating"]).all()
        assert np.array_equal(d0[k]["delay"], d1[k]["delay"])
        assert c0[k]["batches"] == c1[k]["batches"] and c0[k]["pipeline"] == c1[k]["pipeline"]
    assert any((d1[k]["dating"] < d0[k]["dating"]).any() for k in d0)


def test_output_dir_none_is_default_folder():
    assert S.output_dir("none") == config.OUTPUT_DIR / "simulation"


def test_output_dir_for_scenario_is_subfolder():
    assert S.output_dir("short_mix25") == config.OUTPUT_DIR / "simulation" / "short_mix25"


def test_cli_rejects_unknown_scenario():
    with pytest.raises(SystemExit):
        S.main(["--scenario", "bogus"])


# ---------------------------------------------------------------------------
# Demand-collapse scenarios
# ---------------------------------------------------------------------------
def _demand(n_pairs=78):
    days = pd.date_range("2025-03-01", "2025-12-31")
    return days, {("L", f"M{i:03d}"): np.full(len(days), 10.0) for i in range(n_pairs)}


def test_collapse_hits_the_stated_share_from_the_start_date_only():
    days, dem = _demand()
    out = S.collapse_demand(dem, days, "collapse_80", seed=5)
    hit = [k for k in dem if not np.array_equal(out[k], dem[k])]
    assert len(hit) == 16
    after = days >= config.SIM_COLLAPSE_START
    for k in hit:
        assert (out[k][~after] == 10.0).all() and (out[k][after] == 2.0).all()
    assert all(np.array_equal(out[k], dem[k]) for k in dem if k not in hit)


def test_collapse_50_halves_and_rounds_to_whole_units():
    days, dem = _demand(10)
    dem = {k: np.full(len(days), 7.0) for k in dem}
    out = S.collapse_demand(dem, days, "collapse_50", seed=5)
    vals = {v for k in out for v in out[k]}
    assert vals <= {7.0, 4.0}          # round(3.5) -> 4 (half away from zero, not banker's rounding)


def test_collapse_is_deterministic_and_does_not_modify_the_input():
    days, dem = _demand()
    before = {k: v.copy() for k, v in dem.items()}
    a = S.collapse_demand(dem, days, "collapse_80", seed=5)
    b = S.collapse_demand(dem, days, "collapse_80", seed=5)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert all(np.array_equal(dem[k], before[k]) for k in dem)


def test_non_collapse_scenarios_leave_demand_alone():
    days, dem = _demand(5)
    for name in ("none", "short_mix25"):
        out = S.collapse_demand(dem, days, name, seed=5)
        assert all(np.array_equal(out[k], dem[k]) for k in dem)


def test_collapse_scenarios_leave_shelf_lives_alone():
    a = np.array([30, 400, 900])
    assert np.array_equal(S.apply_scenario(a, "collapse_80", np.random.default_rng(0)), a)
