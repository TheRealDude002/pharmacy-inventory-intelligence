"""Alternative forecasters and ablations for the model assessment (scratch, not in the repo)."""
import numpy as np
import pandas as pd

from pharmacy_inventory import config, data as D, backtest as B
from pharmacy_inventory.forecast import DemandForecaster, PanelForecaster

# --------------------------------------------------------------------------- GLM variants
def glm_variant(ds, panel, obs=None, **params):
    obs = D.uncensored_observations(panel) if obs is None else obs
    pf = PanelForecaster(obs, ds.combos, DemandForecaster(**params))
    return lambda o, h: pf.forecast(o, h)


def glm_zerofill(ds, panel):
    obs = panel[["location_id", "medicine_id", "date", "dispensed"]].rename(columns={"dispensed": "y"})
    return glm_variant(ds, panel, obs=obs)


def glm_nopool(ds, panel):
    """One independent GLM per site-medicine pair (no sharing across sites)."""
    obs = D.uncensored_observations(panel)
    model = DemandForecaster()
    by = {k: g.sort_values("date").reset_index(drop=True) for k, g in obs.groupby(["location_id", "medicine_id"])}
    elig = PanelForecaster(obs, ds.combos).eligible

    def fc(origin, horizon):
        out = {}
        for k in elig(origin):
            g = by.get(k)
            if g is None:
                continue
            g = g.loc[g["date"] <= origin]
            if g.empty:
                continue
            res, _ = model.forecast_medicine(g, [k[0]], origin, horizon)
            if res.get(k[0]) is not None:
                out[k] = res[k[0]]
        return out
    return fc


# --------------------------------------------------------------------------- simple series helpers
def _series(panel):
    out = {}
    for k, g in panel.groupby(["location_id", "medicine_id"]):
        g = g.sort_values("date")
        out[k] = (g["date"].iloc[0], np.where(g["censored"], np.nan, g["dispensed"]).astype(float))
    return out


def _wmean(y, a, b, min_n=1):
    a, b = max(a, 0), min(b, len(y) - 1)
    if b < a:
        return np.nan
    w = y[a:b + 1]
    w = w[~np.isnan(w)]
    return float(w.mean()) if len(w) >= min_n else np.nan


def snaive364(panel):
    """Same week last year (364 days back) x recent level ratio x weekday profile."""
    ser = _series(panel)

    def fc(origin, horizon):
        out = {}
        for k, (d0, y) in ser.items():
            n_hist = (origin - d0).days + 1
            if n_hist < config.MIN_HISTORY_DAYS:
                continue
            o = n_hist - 1
            yy = y[:o + 1]
            base = _wmean(yy, o - 55, o, 10)
            if np.isnan(base):
                base = 0.0
            dow0 = [d.dayofweek for d in pd.date_range(d0, periods=o + 1)]
            dow0 = np.array(dow0)
            prof = np.array([np.nanmean(yy[-56:][dow0[-56:] == w]) if np.any(~np.isnan(yy[-56:][dow0[-56:] == w])) else base
                             for w in range(7)])
            wd = prof / prof.mean() if prof.mean() > 0 else np.ones(7)
            recent = _wmean(yy, o - 27, o, 10)
            ly_recent = _wmean(yy, o - 364 - 27, o - 364, 10)
            r = np.clip(recent / ly_recent, 0.5, 2.0) if (not np.isnan(recent) and not np.isnan(ly_recent) and ly_recent > 0) else np.nan
            arr = []
            for d in horizon:
                t = (d - d0).days
                lyw = _wmean(yy, t - 364 - 3, t - 364 + 3, 4)
                if np.isnan(lyw) or np.isnan(r):
                    arr.append(max(base, 0) * wd[d.dayofweek])
                else:
                    arr.append(lyw * r * wd[d.dayofweek])
            out[k] = np.array(arr, float)
        return out
    return fc


def tsb(panel, alpha=0.1, beta=0.1):
    """Teunter-Syntetos-Babai intermittent-demand method, flat forecast."""
    ser = _series(panel)

    def fc(origin, horizon):
        out = {}
        for k, (d0, y) in ser.items():
            n_hist = (origin - d0).days + 1
            if n_hist < config.MIN_HISTORY_DAYS:
                continue
            yy = y[:n_hist][-365:]
            yy = yy[~np.isnan(yy)]
            if len(yy) == 0:
                continue
            p = float((yy[:28] > 0).mean()); z = float(yy[:28][yy[:28] > 0].mean()) if (yy[:28] > 0).any() else 1.0
            for v in yy[28:]:
                I = 1.0 if v > 0 else 0.0
                p += beta * (I - p)
                if I:
                    z += alpha * (v - z)
            out[k] = np.full(len(horizon), p * z)
        return out
    return fc


# --------------------------------------------------------------------------- global GBM
class GBM:
    """Pooled LightGBM (Poisson) with direct multi-horizon features and a log-level offset."""

    def __init__(self, ds, panel, n_estimators=300, with_ly=True):
        import lightgbm as lgb
        self.lgb = lgb
        self.ds = ds
        self.with_ly = with_ly
        self.n_estimators = n_estimators
        self.ser = _series(panel)
        cats = sorted(ds.combos["therapeutic_category"].unique())
        locs = sorted(ds.combos.index.get_level_values(0).unique())
        self.cat = {k: cats.index(ds.combos.loc[k, "therapeutic_category"]) for k in ds.keys}
        self.loc = {k: locs.index(k[0]) for k in ds.keys}
        self.cum = {}
        for k, (d0, y) in self.ser.items():
            v = np.where(np.isnan(y), 0.0, y); c = (~np.isnan(y)).astype(float)
            self.cum[k] = (np.concatenate([[0.0], np.cumsum(v)]), np.concatenate([[0.0], np.cumsum(c)]))
        self.table = self._build_train_table()

    def _win(self, k, a, b, min_n):
        S, C = self.cum[k]
        n = len(S) - 1
        a, b = max(a, 0), min(b, n - 1)
        if b < a:
            return np.nan
        cnt = C[b + 1] - C[a]
        return (S[b + 1] - S[a]) / cnt if cnt >= min_n else np.nan

    def _feats(self, k, c, hs):
        d0 = self.ser[k][0]
        l28 = self._win(k, c - 27, c, 10)
        l56 = self._win(k, c - 55, c, 20)
        l7 = self._win(k, c - 6, c, 3)
        base = l28 if not np.isnan(l28) and l28 > 0 else l56
        if np.isnan(base) or base <= 0:
            return None
        l7 = base if np.isnan(l7) else l7
        l56 = base if np.isnan(l56) else l56
        lyb = self._win(k, c - 364 - 27, c - 364, 10) if self.with_ly else np.nan
        rows = []
        for h in hs:
            t = c + h
            td = d0 + pd.Timedelta(days=int(t))
            ang = 2 * np.pi * td.dayofyear / 365.25
            lyr = np.nan
            if self.with_ly and not np.isnan(lyb) and lyb > 0:
                lyt = self._win(k, t - 364 - 3, t - 364 + 3, 4)
                lyr = lyt / lyb if not np.isnan(lyt) else np.nan
            rows.append([np.log(base), l7 / base, l56 / base, lyr, td.dayofweek, np.sin(ang), np.cos(ang),
                         np.sin(2 * ang), np.cos(2 * ang), (td - config.EPOCH).days / 365.25, h,
                         self.cat[k], self.loc[k], t])
        return np.array(rows, float), base

    COLS = ["log_base", "r7", "r56", "ly_ratio", "dow", "s1", "c1", "s2", "c2", "trend", "h", "cat", "loc", "t_idx"]

    def _build_train_table(self):
        out = []
        for k, (d0, y) in self.ser.items():
            n = len(y)
            for c in range(56, n - 1):
                if (d0 + pd.Timedelta(days=c)).dayofweek != 6:
                    continue
                hs = [h for h in range(1, 31) if c + h < n]
                if not hs:
                    continue
                f = self._feats(k, c, hs)
                if f is None:
                    continue
                X, base = f
                yt = np.array([y[c + h] for h in hs])
                ok = ~np.isnan(yt)
                if ok.any():
                    df = pd.DataFrame(X[ok], columns=self.COLS)
                    df["y"] = np.clip(yt[ok], 0, None); df["base"] = base; df["t_date"] = [d0 + pd.Timedelta(days=int(c + h)) for h in np.array(hs)[ok]]
                    out.append(df)
        return pd.concat(out, ignore_index=True)

    def forecaster(self):
        feat = [c for c in self.COLS if c != "t_idx"]

        def fc(origin, horizon):
            tr = self.table[self.table["t_date"] <= origin]
            ds_ = self.lgb.Dataset(tr[feat], tr["y"], init_score=tr["log_base"], categorical_feature=["cat", "loc"],
                                   free_raw_data=False)
            m = self.lgb.train(dict(objective="poisson", learning_rate=0.05, num_leaves=15, min_data_in_leaf=200,
                                    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                                    verbose=-1, seed=7, num_threads=4), ds_, num_boost_round=self.n_estimators)
            out = {}
            for k in self.ds.keys:
                d0 = self.ser[k][0]
                if (origin - d0).days + 1 < config.MIN_HISTORY_DAYS:
                    continue
                c = (origin - d0).days
                hs = list(range(1, len(horizon) + 1))
                f = self._feats(k, c, hs)
                if f is None:
                    continue
                X, base = f
                raw = m.predict(pd.DataFrame(X[:, :len(feat)], columns=feat), raw_score=True)
                out[k] = np.exp(raw + X[:, 0])
            return out
        return fc


# --------------------------------------------------------------------------- combinators
def cached(fn):
    store = {}

    def g(o, h):
        if o not in store:
            store[o] = fn(o, h)
        return store[o]
    return g


def blend(fns, weights=None):
    w = np.ones(len(fns)) / len(fns) if weights is None else np.asarray(weights, float)

    def g(o, h):
        outs = [f(o, h) for f in fns]
        keys = set(outs[0]).intersection(*[set(x) for x in outs[1:]])
        return {k: sum(wi * x[k] for wi, x in zip(w, outs)) for k in keys}
    return g


# --------------------------------------------------------------------------- hierarchical partial pooling
import pharmacy_inventory.forecast as _F
_ORIG_IRLS = _F.irls_poisson
HP = {"beta0": None, "lam": 0.0}


def _irls_prior(X, y, weights=None, ridge=None, n_iter=50, tol=1e-8):
    """irls_poisson with an extra penalty lam*(beta - beta0)^2 on the shared columns."""
    if HP["beta0"] is None:
        return _ORIG_IRLS(X, y, weights, ridge, n_iter, tol)
    n, p = X.shape
    w = np.ones(n) if weights is None else weights
    r = np.zeros(p) if ridge is None else ridge
    b0 = np.zeros(p); m = np.zeros(p)
    q = len(HP["beta0"]); b0[:q] = HP["beta0"]; m[:q] = HP["mask"]
    pen = HP["lam"] * m
    beta = np.zeros(p); eta = np.full(n, np.log(max(y.mean(), 1e-3)))
    for _ in range(n_iter):
        mu = np.exp(np.clip(eta, -20, 20)); z = eta + (y - mu) / mu
        xtw = X.T * (w * mu)
        beta_new = np.linalg.solve(xtw @ X + np.diag(r + pen), xtw @ z + pen * b0)
        eta = X @ beta_new
        done = np.max(np.abs(beta_new - beta)) < tol; beta = beta_new
        if done:
            break
    return beta


_F.irls_poisson = _irls_prior


def glm_hier(ds, panel, lam=3000.0, window=None):
    """Per-medicine GLM whose trend / weekday / seasonal coefficients are shrunk towards
    those of the therapeutic category (fitted on all the category's medicines)."""
    obs = D.uncensored_observations(panel)
    if window:
        pass
    model = DemandForecaster()
    pf = PanelForecaster(obs, ds.combos, model)
    cat_of = ds.combos.reset_index().drop_duplicates("medicine_id").set_index("medicine_id")["therapeutic_category"].to_dict()
    meds_by_cat = {}
    for m, c in cat_of.items():
        meds_by_cat.setdefault(c, []).append(m)

    def fc(origin, horizon):
        o = obs if not window else obs[obs.date > origin - pd.Timedelta(days=window)]
        p = PanelForecaster(o, ds.combos, model) if window else pf
        keys = p.eligible(origin)
        priors = {}
        HP["beta0"] = None
        for c, meds in meds_by_cat.items():
            g = pd.concat([p.by_med[m].assign(location_id=lambda x, m=m: x["location_id"] + "|" + m)
                           for m in meds if m in p.by_med])
            g = g[g["date"] <= origin]
            fit = model.fit_medicine(g)
            nl = len(fit.locations)
            priors[c] = fit.beta[nl:fit.n_base]
        by_med = {}
        for loc, med in keys:
            by_med.setdefault(med, []).append(loc)
        out = {}
        for med, locs in by_med.items():
            g = p.by_med.get(med)
            if g is None:
                continue
            g = g[g["date"] <= origin]
            if g.empty:
                continue
            nl = g["location_id"].nunique(); pri = priors[cat_of[med]]
            HP["beta0"] = np.concatenate([np.zeros(nl), pri]); HP["mask"] = np.concatenate([np.zeros(nl), np.ones(len(pri))])
            HP["lam"] = lam
            res, _ = model.forecast_medicine(g, locs, origin, horizon)
            HP["beta0"] = None
            for l, a in res.items():
                if a is not None:
                    out[(l, med)] = a
        return out
    return fc
