"""Ordering policies.

New policy (order-up-to, service-level and expiry aware)
--------------------------------------------------------
At each review, for one combo with lead time L and review period R:

1. Protection interval P = L + R days. Order-up-to level
   S = q_alpha(demand over P) from the negative binomial in
   :mod:`pharmacy_inventory.uncertainty` (alpha = service level, 95%).
2. Inventory position IP = stock projected to be **used before expiry**
   (FEFO projection, see :mod:`pharmacy_inventory.expiry`) + open orders.
   Stock that will expire on the shelf does not count as cover.
3. Order Q = S - IP, rounded up to the pack multiple.
4. Expiry cap: a new receipt (planning dating = 25th percentile of the
   combo's observed dating) must be consumable, with a 14-day buffer,
   after the stock ahead of it is used. Q is cut to that cap (in whole
   packs, never below one pack when an order is needed).

Legacy policy (reproduced from the original pipeline)
-----------------------------------------------------
reorder point = forecast daily rate x L x 1.2 (20% safety stock);
order = reorder point - on hand - on order, rounded up to the pack multiple.
The rate is the mean of the legacy 30-day forecast, replaced by the mean of
non-zero days in the last 90 when the forecast falls below 25% of it.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import config
from . import uncertainty as U


@dataclass
class OrderDecision:
    order_up_to: float
    position: float
    raw_qty: float
    cap_qty: float
    qty: int
    capped: bool


def new_policy(daily_mean, usable_on_hand, on_order, lead, pack, c, dating_days,
               service_level=None, review=None, buffer_days=None) -> OrderDecision:
    """``daily_mean``: forecast for day+1, day+2, ... long enough to cover L + dating."""
    a = config.SERVICE_LEVEL if service_level is None else service_level
    R = config.REVIEW_PERIOD_DAYS if review is None else review
    buf = config.EXPIRY_BUFFER_DAYS if buffer_days is None else buffer_days
    f = np.asarray(daily_mean, float)
    P = lead + R
    S = U.nb_quantile(f[:P].sum(), c, a)
    IP = usable_on_hand + on_order
    raw = S - IP
    if raw <= 0:
        return OrderDecision(S, IP, raw, np.inf, 0, False)
    qty = int(math.ceil(raw / pack) * pack)
    # expiry cap: demand the new batch can serve before it expires
    life = max(1, int(dating_days) - buf)
    ahead = max(0.0, IP - f[:max(lead - 1, 0)].sum())
    window = f[max(lead - 1, 0):max(lead - 1, 0) + life]
    if len(window) < life:
        window = np.concatenate([window, np.full(life - len(window), f[-28:].mean())])
    cap = max(0.0, window.sum() - ahead)
    capped = False
    if qty > cap:
        qty = max(pack, int(math.floor(cap / pack) * pack))
        capped = True
    return OrderDecision(S, IP, raw, cap, qty, capped)


def legacy_rate(forecast_30d, recent_series):
    """Legacy operational daily rate (mean forecast with the stockout adjustment)."""
    r = float(np.mean(forecast_30d))
    pool = recent_series[-90:]
    pool = pool[pool > 0]
    nz = float(pool.mean()) if len(pool) else 0.0
    if nz > 0 and r < 0.25 * nz:
        r = nz
    return r


def legacy_policy(rate, on_hand, on_order, lead, pack) -> OrderDecision:
    rop = rate * lead * (1.0 + config.LEGACY_SAFETY_STOCK_FRAC)
    raw = rop - on_hand - on_order
    qty = int(math.ceil(raw / pack) * pack) if raw > 0 else 0
    return OrderDecision(rop, on_hand + on_order, raw, np.inf, qty, False)
