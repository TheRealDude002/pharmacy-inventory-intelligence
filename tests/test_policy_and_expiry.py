import numpy as np
import pandas as pd

from pharmacy_inventory import expiry as E
from pharmacy_inventory import policy as P

AS_OF = pd.Timestamp("2025-12-31")


def _batches(*rows):
    return pd.DataFrame(rows, columns=["batch_id", "expiry_date", "quantity_on_hand"])


def test_fefo_uses_earliest_expiry_first_and_flags_waste():
    f = np.full(400, 10.0)                                   # 10 units/day
    b = _batches(("a", AS_OF + pd.Timedelta(days=11), 500),  # only ~100 can be used
                 ("b", AS_OF + pd.Timedelta(days=300), 500))
    p = E.project_batches(b, AS_OF, f, c=0.0)
    assert p.loc[0, "projected_used_units"] == 100           # 10 days x 10/day
    assert p.loc[0, "projected_waste_units"] == 400
    assert p.loc[0, "prob_waste"] > 0.99
    assert p.loc[1, "projected_waste_units"] == 0


def test_usable_stock_excludes_stock_that_will_expire():
    f = np.full(400, 10.0)
    b = _batches(("a", AS_OF + pd.Timedelta(days=11), 500))
    assert E.usable_stock(b, AS_OF, f) == 100


def test_order_up_to_orders_the_gap_in_whole_packs():
    f = np.full(60, 20.0)
    d = P.new_policy(f, usable_on_hand=0, on_order=0, lead=10, pack=50, c=0.0, dating_days=720)
    assert d.qty > 0 and d.qty % 50 == 0
    assert d.qty >= d.raw_qty and not d.capped


def test_no_order_when_position_covers_protection_interval():
    f = np.full(60, 20.0)
    assert P.new_policy(f, 5000, 0, 10, 50, 0.0, 720).qty == 0


def test_expiry_cap_limits_order_for_short_dated_supply():
    f = np.full(120, 20.0)
    d = P.new_policy(f, 0, 0, 10, 50, 0.0, dating_days=20)   # 6 usable days x 20/day = 120 units
    assert d.capped and d.qty == 100 and d.qty < d.raw_qty


def test_service_level_increases_the_order():
    f = np.full(60, 20.0)
    lo = P.new_policy(f, 0, 0, 10, 10, 0.05, 720, service_level=0.80).qty
    hi = P.new_policy(f, 0, 0, 10, 10, 0.05, 720, service_level=0.99).qty
    assert hi > lo


def test_legacy_policy_reproduces_the_original_rule():
    d = P.legacy_policy(rate=100.0, on_hand=500, on_order=0, lead=10, pack=100)
    assert d.order_up_to == 1200.0 and d.qty == 700          # 1.2 x 100 x 10 = 1200; 1200 - 500 = 700
