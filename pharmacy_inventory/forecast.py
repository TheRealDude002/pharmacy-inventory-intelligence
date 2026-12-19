"""Daily demand forecaster.

For each medicine, one Poisson GLM is fitted jointly over all locations that
stock it:

    log E[y(l, d)] = a(l) + b*t(d) + weekday(d) + sum_k s_k sin(2*pi*k*doy/365.25)
                     + c_k cos(2*pi*k*doy/365.25) + sum_j g(l, j) * 1[d >= tau(l, j)]

* y(l, d): units dispensed at location l on day d, **uncensored days only**
  (see :mod:`pharmacy_inventory.data`).
* a(l): location intercepts. Trend, weekday profile and the annual seasonal
  shape (3 Fourier pairs) are shared across a medicine's locations, so a
  location with short history borrows the shape from the others.
* Transient surges (outbreak-like runs of significantly elevated demand,
  shorter than ``surge_max_days``) are detected from the residuals of a
  first fit and given zero weight in the final fit and in the level window,
  so a single bad winter does not get baked into the seasonal profile.
* tau(l, j): persistent level shifts per location (formulary changes, ward
  closures, programme starts and ends) found by binary segmentation of
  weekly observed/fitted sums with a dispersion-scaled BIC penalty and a
  4-week minimum segment length. They enter the GLM as step dummies, so the
  shared seasonal shape is estimated net of them.
* Partial pooling across medicines: the trend, weekday and seasonal coefficients
  of each medicine are shrunk towards those of its therapeutic category (fitted
  on all the category's medicines with the same procedure). With plenty of data
  the medicine's own estimates dominate; with a short history the category shape
  is borrowed. ``pooling_strength = 0`` switches this off.
* The forecast is the GLM mean times a shrunk recent level ratio
  (observed / fitted over the last 42 clean days of the current segment).
* Fast level-change detection: the weekly shift detector needs four weeks in the
  new regime, so the level ratio also runs a tail test. For windows of 7 to 42
  days ending at the origin, a Poisson likelihood-ratio test compares the window's
  observed/fitted ratio with the ratio over the preceding baseline (outbreak days
  excluded). If the best window is significant and the change is large enough, the
  level ratio is taken over that window alone, so a drop is reflected within about
  a week instead of one to two months. A rise is accepted early only as a recovery
  after a detected drop: an outbreak looks identical to any other rise at its onset,
  and chasing outbreaks was measured to raise error from 4.6% to over 6%. Other
  rises wait for the weekly detector. ``tail_z = 0`` switches the test off.

All coefficients are fitted by ridge-penalised IRLS in NumPy; fitting all 27
medicines takes about two seconds.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def design_matrix(dates, loc_index, n_loc, n_harmonics):
    """[location one-hot | trend | 6 weekday dummies | 2K Fourier terms]."""
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    x_loc = np.zeros((n, n_loc))
    x_loc[np.arange(n), loc_index] = 1.0
    t = ((dates - config.EPOCH).days.to_numpy() / 365.25)[:, None] - 1.0
    dow = dates.dayofweek.to_numpy()
    x_dow = np.stack([(dow == k + 1).astype(float) for k in range(6)], axis=1)
    ang = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    four = []
    for j in range(1, n_harmonics + 1):
        four += [np.sin(j * ang)[:, None], np.cos(j * ang)[:, None]]
    return np.hstack([x_loc, t, x_dow] + four)


def irls_poisson(X, y, weights=None, ridge=None, n_iter=50, tol=1e-8, prior=None):
    """Ridge-penalised Poisson regression (log link) by iteratively reweighted least squares.

    ``prior = (beta0, strength)`` adds ``strength * (beta - beta0)^2`` for the leading
    columns (both arrays may be shorter than the number of columns; the rest get 0).
    """
    n, p = X.shape
    w = np.ones(n) if weights is None else weights
    r = np.zeros(p) if ridge is None else ridge
    b0 = np.zeros(p)
    pen = np.zeros(p)
    if prior is not None:
        q = len(prior[0])
        b0[:q] = prior[0]
        pen[:q] = prior[1]
    beta = np.zeros(p)
    eta = np.full(n, np.log(max(y.mean(), 1e-3)))
    for _ in range(n_iter):
        mu = np.exp(np.clip(eta, -20, 20))
        z = eta + (y - mu) / mu
        xtw = X.T * (w * mu)
        beta_new = np.linalg.solve(xtw @ X + np.diag(r + pen), xtw @ z + pen * b0)
        eta = X @ beta_new
        done = np.max(np.abs(beta_new - beta)) < tol
        beta = beta_new
        if done:
            break
    return beta


def flag_surges(dates, y, mu, z=3.0, min_excess=0.15, max_days=45, window=7):
    """Boolean mask of days inside a transient positive demand surge.

    A day is flagged when the centred 7-day observed total exceeds the fitted
    total by more than ``z`` Poisson standard deviations and ``min_excess``
    relative, dilated by two days each side. Runs longer than ``max_days``
    are persistent shifts, not surges, and are left unflagged.
    """
    full = pd.date_range(dates.min(), dates.max(), freq="D")
    s = pd.Series(y, index=dates).reindex(full)
    m = pd.Series(mu, index=dates).reindex(full)
    sy = s.fillna(0).rolling(window, center=True, min_periods=1).sum()
    sm = m.fillna(0).rolling(window, center=True, min_periods=1).sum()
    cnt = s.notna().astype(float).rolling(window, center=True, min_periods=1).sum()
    excess = sy - sm
    flag = (excess > z * np.sqrt(np.maximum(sm, 1.0))) & (excess > min_excess * sm) & (cnt >= 3)
    f = flag.rolling(5, center=True, min_periods=1).max().astype(bool).to_numpy().copy()
    if max_days:
        i, n = 0, len(f)
        while i < n:
            if f[i]:
                j = i
                while j < n and f[j]:
                    j += 1
                if j - i > max_days:
                    f[i:j] = False
                i = j
            else:
                i += 1
    return pd.Series(f, index=full).reindex(dates).to_numpy()


def _segment_loglik(Y, F):
    if Y <= 0 or F <= 0:
        return 0.0
    return Y * np.log(Y / F) - Y


def find_level_shifts(Yw, Fw, min_len=4, max_count=3, penalty=12.0, min_change=0.2):
    """Binary segmentation of weekly (observed, fitted) totals; returns change indices."""
    n = len(Yw)
    cps, segs = [], [(0, n)]

    def best_split(a, b):
        Ya, Fa = Yw[a:b].sum(), Fw[a:b].sum()
        base = _segment_loglik(Ya, Fa)
        best = (0.0, None)
        cy, cf = np.cumsum(Yw[a:b]), np.cumsum(Fw[a:b])
        for k in range(min_len, b - a - min_len + 1):
            y1, f1 = cy[k - 1], cf[k - 1]
            y2, f2 = Ya - y1, Fa - f1
            if y1 <= 0 or y2 <= 0:
                continue
            if abs(np.log((y1 / f1) / (y2 / f2))) < min_change:
                continue
            g = _segment_loglik(y1, f1) + _segment_loglik(y2, f2) - base
            if g > best[0]:
                best = (g, a + k)
        return best

    while len(cps) < max_count:
        cand = []
        for a, b in segs:
            if b - a >= 2 * min_len:
                g, k = best_split(a, b)
                if k is not None:
                    cand.append((g, k, a, b))
        if not cand:
            break
        g, k, a, b = max(cand)
        if g <= penalty:
            break
        cps.append(k)
        segs.remove((a, b))
        segs += [(a, k), (k, b)]
    return sorted(cps)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass
class MedicineFit:
    beta: np.ndarray
    locations: dict                  # location_id -> column index
    n_base: int                      # columns before the level-shift dummies
    shifts: dict                     # location_id -> list of shift start weeks
    surge: np.ndarray                # per training row: flagged as surge
    train_dates: np.ndarray = field(repr=False, default=None)
    train_locs: np.ndarray = field(repr=False, default=None)
    train_y: np.ndarray = field(repr=False, default=None)


def _week(dates):
    return ((pd.DatetimeIndex(dates) - config.EPOCH).days // 7).to_numpy()


class DemandForecaster:
    def __init__(self, **params):
        p = dict(config.FORECAST_PARAMS)
        p.update(params)
        self.p = p

    # --- fitting -----------------------------------------------------------
    def _ridge(self, n_loc, n_base, n_shift):
        K = self.p["n_harmonics"]
        r = np.full(n_base + n_shift, self.p["ridge_other"])
        r[:n_loc] = 0.0
        r[n_base - 2 * K:n_base] = self.p["ridge_seasonal"]
        r[n_base:] = 0.01
        return r

    def _surges(self, y, mu, dates, locs, loc_ids):
        out = np.zeros(len(y), bool)
        for l in loc_ids:
            idx = np.where(locs == l)[0]
            out[idx] = flag_surges(pd.DatetimeIndex(dates[idx]), y[idx], mu[idx],
                                   self.p["surge_z"], self.p["surge_min_excess"],
                                   self.p["surge_max_days"])
        return out

    def _prior(self, prior, n_loc, nb):
        """(beta0, strength) over the base columns, or None. ``prior`` holds the
        category's trend / weekday / seasonal coefficients."""
        lam = self.p["pooling_strength"]
        if prior is None or lam <= 0:
            return None
        b0 = np.zeros(nb)
        pen = np.zeros(nb)
        b0[n_loc:] = prior
        pen[n_loc:] = lam
        return b0, pen

    def fit_medicine(self, obs: pd.DataFrame, prior=None) -> MedicineFit:
        """``obs``: uncensored rows (location_id, date, y) of one medicine.
        ``prior``: optional category coefficients to shrink towards (see module docstring)."""
        loc_ids = sorted(obs["location_id"].unique())
        li = {l: i for i, l in enumerate(loc_ids)}
        n_loc = len(loc_ids)
        dates = obs["date"].to_numpy()
        locs = obs["location_id"].to_numpy()
        y = obs["y"].to_numpy(float)
        X0 = design_matrix(dates, obs["location_id"].map(li).to_numpy(), n_loc,
                           self.p["n_harmonics"])
        nb = X0.shape[1]
        ridge0 = self._ridge(n_loc, nb, 0)
        pr = self._prior(prior, n_loc, nb)
        beta = irls_poisson(X0, y, ridge=ridge0, prior=pr)
        surge = self._surges(y, np.exp(X0 @ beta), dates, locs, loc_ids)
        beta = irls_poisson(X0, y, weights=(~surge).astype(float), ridge=ridge0, prior=pr)
        mu = np.exp(X0 @ beta)

        # persistent level shifts, per location, on surge-cleaned weekly totals
        week = _week(dates)
        shifts, cols = {}, []
        mw = self.p["shift_min_weeks"]
        for l in loc_ids:
            m = (locs == l) & ~surge
            shifts[l] = []
            if m.sum() < 7 * 2 * mw:
                continue
            g = (pd.DataFrame({"w": week[m], "y": y[m], "f": mu[m]})
                 .groupby("w").agg(y=("y", "sum"), f=("f", "sum"), n=("y", "size")))
            g = g.loc[g["n"] >= 4]
            if len(g) < 2 * mw:
                continue
            Yw, Fw = g["y"].to_numpy(float), g["f"].to_numpy(float)
            r0 = Yw.sum() / Fw.sum()
            d = Yw[1:] / Fw[1:] - Yw[:-1] / Fw[:-1]
            if len(d) > 2:
                phi = max(1.0, float(np.var(d) / 2 / np.mean(1.0 / Fw) / r0))
            else:
                phi = max(1.0, float(np.sum((Yw - r0 * Fw) ** 2 / (r0 * Fw)) / max(len(Yw) - 1, 1)))
            pen = self.p["shift_penalty"] * phi * np.log(len(Yw))
            cps = find_level_shifts(Yw, Fw, mw, self.p["shift_max_count"], pen,
                                    self.p["shift_min_change"])
            wk = g.index.to_numpy()
            shifts[l] = [int(wk[k]) for k in cps]
            for w0 in shifts[l]:
                cols.append(((locs == l) & (week >= w0)).astype(float))
        if cols:
            X = np.hstack([X0, np.column_stack(cols)])
            ridge = self._ridge(n_loc, nb, len(cols))
            beta = irls_poisson(X, y, ridge=ridge, prior=pr)
            surge = self._surges(y, np.exp(X @ beta), dates, locs, loc_ids)
            beta = irls_poisson(X, y, weights=(~surge).astype(float), ridge=ridge, prior=pr)
        return MedicineFit(beta=beta, locations=li, n_base=nb, shifts=shifts, surge=surge,
                           train_dates=dates, train_locs=locs, train_y=y)

    # --- prediction --------------------------------------------------------
    def _design_for(self, fit: MedicineFit, loc, dates):
        dates = pd.DatetimeIndex(dates)
        n = len(dates)
        X0 = design_matrix(dates, np.full(n, fit.locations[loc]), len(fit.locations),
                           self.p["n_harmonics"])
        n_shift = len(fit.beta) - fit.n_base
        if n_shift == 0:
            return X0
        week = _week(dates)
        S = np.zeros((n, n_shift))
        j = 0
        for l in fit.locations:
            for w0 in fit.shifts[l]:
                if l == loc:
                    S[:, j] = week >= w0
                j += 1
        return np.hstack([X0, S])

    def glm_mean(self, fit: MedicineFit, loc, dates):
        return np.exp(self._design_for(fit, loc, dates) @ fit.beta)

    def _last_drop_size(self, fit: MedicineFit, loc):
        """|log change| of the location's most recent level shift if it was a drop, else 0.

        A rise after a drop is probably a recovery to the earlier level, which (unlike an
        outbreak) is a persistent change worth acting on early."""
        j = 0
        for l in fit.locations:
            n = len(fit.shifts[l])
            if l == loc:
                if n == 0:
                    return 0.0
                g = float(fit.beta[fit.n_base + j + n - 1])
                return -g if g < -0.2 else 0.0
            j += n
        return 0.0

    def _tail_ratio(self, fit: MedicineFit, loc, origin):
        """Level ratio over the most recent window if it differs significantly from the
        baseline before it, else None (see module docstring)."""
        p = self.p
        m = fit.train_locs == loc
        dts, yv = fit.train_dates[m], fit.train_y[m]
        ok = np.ones(len(dts), bool) if p["tail_use_surge_days"] else ~fit.surge[m]
        seg0 = config.EPOCH + pd.Timedelta(days=7 * fit.shifts[loc][-1]) if fit.shifts.get(loc) else None
        lo = origin - pd.Timedelta(days=p["tail_max_days"] + p["tail_baseline_days"])
        if seg0 is not None:
            lo = max(lo, seg0)
        sel = ok & (dts >= lo.to_datetime64())
        if sel.sum() < p["tail_min_days"] + 14:
            return None
        d, y = dts[sel], yv[sel]
        clean = ~fit.surge[m][sel]       # the baseline excludes outbreak days, so the end of an outbreak is not a "drop"
        f = self.glm_mean(fit, loc, d)
        age = (origin.to_datetime64() - d) / np.timedelta64(1, "D")      # 0 = the origin day
        rebound = self._last_drop_size(fit, loc) if p["tail_rebound_fast"] else 0.0
        best = None
        for k in range(p["tail_min_days"], p["tail_max_days"] + 1, p["tail_step"]):
            w = age < k
            b = (age >= k) & (age < k + p["tail_baseline_days"]) & clean
            if w.sum() < max(4, k // 2) or b.sum() < 14:
                continue
            Y, F, Yb, Fb = y[w].sum(), f[w].sum(), y[b].sum(), f[b].sum()
            if Y <= 0 or Yb <= 0 or F <= 0 or Fb <= 0:
                continue
            rho, rb = Y / F, Yb / Fb
            llr = 2 * (Y * np.log(rho / rb) - (rho - rb) * F) / p["tail_phi"]
            if rho > rb and not (rebound and np.log(rho / rb) >= 0.5 * rebound):
                # a rise that is not a recovery must be sustained: long enough, and every week of it elevated
                if k < p["tail_min_days_up"]:
                    continue
                if p["tail_rise_sustained"]:
                    floor = rb * np.exp(0.5 * np.log(rho / rb))
                    parts = [(age < 3, 2)] + [((age >= j) & (age < j + 7), 4) for j in range(0, k, 7)]
                    if any(w.sum() >= need and f[w].sum() > 0 and y[w].sum() / f[w].sum() < floor
                           for w, need in parts):
                        continue                # a rise that has just ended, or a bump with gaps, is not lasting
            if llr >= p["tail_z"] ** 2 and abs(np.log(rho / rb)) >= p["tail_min_change"]:
                if best is None or llr > best[0]:
                    best = (llr, Y, F)
        if best is None:
            return None
        kk = p["level_prior_units"]
        return float((best[1] + kk) / (best[2] + kk))

    def level_ratio(self, fit: MedicineFit, loc, origin):
        """Shrunk observed/fitted ratio over the recent clean window of the current segment."""
        if self.p["tail_z"] > 0:
            r = self._tail_ratio(fit, loc, origin)
            if r is not None:
                return r
        m = fit.train_locs == loc
        dts = fit.train_dates[m]
        yv = fit.train_y[m]
        keep = ~fit.surge[m]
        cut = origin - pd.Timedelta(days=self.p["level_window_days"] - 1)
        if fit.shifts.get(loc):
            cut = max(cut, config.EPOCH + pd.Timedelta(days=7 * fit.shifts[loc][-1]))
        cut64 = cut.to_datetime64()
        sel = (dts >= cut64) & keep
        if sel.sum() < 7:
            sel = dts >= cut64
        if not sel.any():
            return 1.0
        f = self.glm_mean(fit, loc, dts[sel])
        k = self.p["level_prior_units"]
        return float((yv[sel].sum() + k) / (f.sum() + k))

    def category_prior(self, obs_by_medicine):
        """Trend / weekday / seasonal coefficients of a therapeutic category.

        ``obs_by_medicine``: {medicine_id: uncensored rows (location_id, date, y)}. The
        category is fitted as one pseudo-medicine whose "locations" are the
        site-medicine pairs, so it gets the same surge and level-shift handling.
        """
        parts = [g.assign(location_id=g["location_id"] + "|" + m) for m, g in obs_by_medicine.items()]
        fit = self.fit_medicine(pd.concat(parts, ignore_index=True), prior=None)
        return fit.beta[len(fit.locations):fit.n_base]

    def forecast_medicine(self, obs, locations, origin, horizon, prior=None):
        """Mean daily forecasts {location_id: array} for ``horizon`` dates."""
        fit = self.fit_medicine(obs, prior=prior)
        out = {}
        for l in locations:
            if l not in fit.locations:
                out[l] = None
                continue
            out[l] = self.level_ratio(fit, l, origin) * self.glm_mean(fit, l, horizon)
        return out, fit


class PanelForecaster:
    """Convenience wrapper: forecast every eligible combo at a given origin."""

    def __init__(self, observations: pd.DataFrame, combos: pd.DataFrame, model=None):
        self.model = DemandForecaster() if model is None else model
        self.combos = combos
        self.by_med = {m: g.sort_values("date").reset_index(drop=True)
                       for m, g in observations.groupby("medicine_id")}
        cat = combos.reset_index().drop_duplicates("medicine_id").set_index("medicine_id")["therapeutic_category"]
        self.category_of = cat.to_dict()

    def eligible(self, origin):
        h = (origin - self.combos["first_date"]).dt.days + 1
        return [k for k, ok in zip(self.combos.index, h >= config.MIN_HISTORY_DAYS) if ok]

    def _category_priors(self, origin):
        by_cat = {}
        for m, g in self.by_med.items():
            g = g.loc[g["date"] <= origin]
            if not g.empty:
                by_cat.setdefault(self.category_of.get(m), {})[m] = g
        return {c: self.model.category_prior(d) for c, d in by_cat.items() if c is not None}

    def forecast(self, origin, horizon, keys=None, return_fits=False):
        """Returns {(location_id, medicine_id): np.ndarray of daily means}."""
        keys = self.eligible(origin) if keys is None else keys
        by_med = {}
        for loc, med in keys:
            by_med.setdefault(med, []).append(loc)
        out, fits = {}, {}
        priors = self._category_priors(origin) if self.model.p["pooling_strength"] > 0 else {}
        for med, locs in by_med.items():
            g = self.by_med.get(med)
            if g is None:
                continue
            g = g.loc[g["date"] <= origin]
            if g.empty:
                continue
            res, fit = self.model.forecast_medicine(g, locs, origin, horizon,
                                                    prior=priors.get(self.category_of.get(med)))
            fits[med] = fit
            for l, a in res.items():
                if a is not None:
                    out[(l, med)] = a
        return (out, fits) if return_fits else out
