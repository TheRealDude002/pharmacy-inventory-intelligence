"""Probabilistic FEFO projection: how much of each batch will expire unused.

Batches are consumed first-expiry-first-out. With forecast cumulative demand
M(t), each batch b (in FEFO order) can only absorb demand that arrives before
it expires and that earlier batches did not absorb:

    used_b  = min(q_b, M(expiry_b - 1) - used_before_b)
    waste_b = q_b - used_b                       (deterministic projection)

Uncertainty: demand to the expiry date is modelled as gamma with variance
M + c*M^2 (see :mod:`pharmacy_inventory.uncertainty`), giving

    P(waste_b > 0) = P(D < used_before_b + q_b)
    E[waste_b]     = E[(used_before_b + q_b - D)+] - E[(used_before_b - D)+]

The legacy alert tiers only looked at days to expiry: a batch 25 days from
expiry that will be used up next week was "Act now", while a batch 200 days
out that the site cannot possibly consume was "Normal".
"""
import numpy as np
import pandas as pd

from . import uncertainty as U


def project_batches(batches: pd.DataFrame, as_of, daily_mean: np.ndarray, c: float) -> pd.DataFrame:
    """Project one combo's active batches.

    ``batches``: columns batch_id, expiry_date, quantity_on_hand (any order).
    ``daily_mean``: forecast mean demand for as_of+1, as_of+2, ... (long enough
    to reach the last expiry; it is extended flat if shorter).
    """
    b = batches.sort_values(["expiry_date", "batch_id"], kind="stable").reset_index(drop=True)
    if b.empty:
        return b.assign(projected_used_units=[], projected_waste_units=[],
                        expected_waste_units=[], prob_waste=[], projected_depletion_date=[])
    horizon = int((b["expiry_date"].max() - as_of).days)
    f = np.asarray(daily_mean, float)
    if len(f) < horizon:
        tail = f[-28:].mean() if len(f) else 0.0
        f = np.concatenate([f, np.full(horizon - len(f), tail)])
    cum = np.concatenate([[0.0], np.cumsum(f)])          # cum[k] = demand in days 1..k
    used_before = 0.0
    rows = []
    for r in b.itertuples():
        k = max(0, int((r.expiry_date - as_of).days) - 1)  # usable days before expiry
        M = cum[min(k, len(cum) - 1)]
        q = float(r.quantity_on_hand)
        used = float(np.clip(M - used_before, 0.0, q))
        exp_waste = float(U.expected_shortfall_below(used_before + q, M, c)
                          - U.expected_shortfall_below(used_before, M, c))
        p_waste = float(U.prob_below(used_before + q, M, c))
        # day FEFO is projected to finish this batch (None if never, within dating)
        target = used_before + q
        dep = None
        if used >= q - 1e-9:
            j = int(np.searchsorted(cum, target))
            dep = as_of + pd.Timedelta(days=j)
        rows.append(dict(projected_used_units=used, projected_waste_units=q - used,
                         expected_waste_units=min(max(exp_waste, 0.0), q), prob_waste=p_waste,
                         projected_depletion_date=dep, demand_to_expiry_units=M))
        used_before += used
    return pd.concat([b, pd.DataFrame(rows)], axis=1)


def usable_stock(batches: pd.DataFrame, as_of, daily_mean) -> float:
    """Units of current stock projected to be consumed before they expire."""
    if batches.empty:
        return 0.0
    p = project_batches(batches, as_of, daily_mean, c=0.0)
    return float(p["projected_used_units"].sum())
