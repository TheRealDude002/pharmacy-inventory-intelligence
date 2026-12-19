import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S = str(ROOT / "outputs" / "assessment")
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from pharmacy_inventory import config, data as D, backtest as B
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
ds=D.load()
R=pd.concat([pd.read_pickle(S+"/exp_rows.pkl"),pd.read_pickle(S+"/hier_rows.pkl")],ignore_index=True)
try:
    E=pd.read_csv(str(ROOT / "outputs" / "evaluation" / "backtest_rows.csv"),parse_dates=["origin"])
    E=E[E.model.isin(["sarima","ets","mixed"])]
    if len(E): R=pd.concat([R,E],ignore_index=True); print("included sarima/ets/mixed rows:",E.model.unique())
except Exception as e: print("no stat rows",e)
R["origin"]=pd.to_datetime(R["origin"])
cost=ds.combos["unit_cost"]; R["unit_cost"]=[cost[(l,m)] for l,m in zip(R.location_id,R.medicine_id)]
R["dev"]=R.origin<config.SELECTION_CUTOFF
glm=R[R.model=="glm"].set_index(["origin","location_id","medicine_id"])
def stats(m):
    r=R[R.model==m]
    d=r.set_index(["origin","location_id","medicine_id"]).join(glm[[]],how="inner")  # same support as glm
    return d
common=None
for m in R.model.unique():
    idx=R[R.model==m].set_index(["origin","location_id","medicine_id"]).index
    common=idx if common is None else common.intersection(idx)
print("common support rows per model:",len(common))
out=[]
for m,g in R.groupby("model"):
    g=g.set_index(["origin","location_id","medicine_id"]).loc[common].reset_index()
    F,Dt=g.F_P.to_numpy(),g.D_P_true.to_numpy()
    s=B.summarize(g)
    # matched-service cover (in-sample k per category) at 95%
    S95=np.zeros(len(g)); k_by={}
    for c,ix in g.groupby("therapeutic_category").groups.items():
        ix=np.asarray(ix); ratio=Dt[ix]/np.maximum(F[ix],1e-9); k=np.quantile(ratio,0.95); k_by[c]=k; S95[ix]=F[ix]*k
    over=np.maximum(S95-Dt,0); short=np.maximum(Dt-S95,0)
    # out-of-sample: k from dev origins per category, scored on holdout
    dev=g.dev.to_numpy(); hold=~dev; S_os=np.full(len(g),np.nan)
    for c,ix in g.groupby("therapeutic_category").groups.items():
        ix=np.asarray(ix); d_ix=ix[dev[ix]]; 
        k=np.quantile(Dt[d_ix]/np.maximum(F[d_ix],1e-9),0.95); S_os[ix]=F[ix]*k
    h=hold
    out.append(dict(model=m, WAPE_struct=s["WAPE_structural"], Bias=s["Bias_structural"], LT_err=s["LT_err_true"], Month_err=s["Month_err_true"],
        MAPE=s["MAPE"], P_err=100*np.abs(F-Dt).sum()/Dt.sum(),
        cover_pct=100*over.sum()/Dt.sum(), cover_usd_per_cycle=(over*g.unit_cost).mean(), k95_mean=np.mean(list(k_by.values())),
        OS_service_hold=100*(Dt[h]<=S_os[h]).mean(), OS_cover_hold=100*np.maximum(S_os[h]-Dt[h],0).sum()/Dt[h].sum(),
        OS_short_hold=100*np.maximum(Dt[h]-S_os[h],0).sum()/Dt[h].sum()))
T=pd.DataFrame(out).set_index("model")
ref=T.loc["glm"]
T["dCover_pts_vs_glm"]=T.cover_pct-ref.cover_pct
T["dCover_rel_pct"]=100*(T.cover_pct/ref.cover_pct-1)
T=T.sort_values("cover_pct")
print(T.round(2).to_string())
T.to_csv(S+"/decision_table.csv")

# paired bootstrap over origins: cover_pct and WAPE_struct difference vs glm
rng=np.random.default_rng(0); origins=sorted(R.origin.unique())
def per_origin(m):
    g=R[R.model==m].set_index(["origin","location_id","medicine_id"]).loc[common].reset_index()
    F,Dt=g.F_P.to_numpy(),g.D_P_true.to_numpy(); S95=np.zeros(len(g))
    for c,ix in g.groupby("therapeutic_category").groups.items():
        ix=np.asarray(ix); S95[ix]=F[ix]*np.quantile(Dt[ix]/np.maximum(F[ix],1e-9),0.95)
    g["over"]=np.maximum(S95-Dt,0); g["Dt"]=Dt
    return g.groupby("origin").agg(over=("over","sum"),Dt=("Dt","sum"),ae=("ae_s","sum"),s=("s","sum"))
base=per_origin("glm")
print("\npaired bootstrap over origins, difference vs glm (positive = worse than glm); 95% CI")
rows=[]
for m in T.index:
    if m in("glm","oracle"): continue
    p=per_origin(m); d_cov=[];d_w=[]
    for _ in range(2000):
        ix=rng.choice(len(origins),len(origins))
        b,q=base.iloc[ix],p.iloc[ix]
        d_cov.append(100*q.over.sum()/q.Dt.sum()-100*b.over.sum()/b.Dt.sum()); d_w.append(100*q.ae.sum()/q.s.sum()-100*b.ae.sum()/b.s.sum())
    rows.append(dict(model=m,dCover=np.mean(d_cov),cover_lo=np.percentile(d_cov,2.5),cover_hi=np.percentile(d_cov,97.5),dWAPE=np.mean(d_w),w_lo=np.percentile(d_w,2.5),w_hi=np.percentile(d_w,97.5)))
B_=pd.DataFrame(rows).round(2); print(B_.to_string(index=False)); B_.to_csv(S+"/decision_bootstrap.csv",index=False)
