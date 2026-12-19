import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S = str(ROOT / "outputs" / "assessment")
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from pharmacy_inventory import config, uncertainty as U
R=pd.read_pickle(S+"/exp_rows.pkl"); R["origin"]=pd.to_datetime(R.origin)
g=R[R.model=="glm"].copy(); dev=g.origin<config.SELECTION_CUTOFF
# NB layer: c per category by method of moments from DEV rows with no censored day in the window (observed A), as the repo does
w=g[dev&(g.cens_P==0)]
c=U.estimate_dispersion(pd.DataFrame(dict(A=w.A_P,F=w.F_P,therapeutic_category=w.therapeutic_category,window_censored_days=0)))
print("c (dev, observed):",{k:round(v,4) for k,v in c.items()})
def S_nb(r,q=0.95): return U.nb_quantile(r.F_P,c[r.therapeutic_category],q)
g["S_nb"]=[S_nb(r) for r in g.itertuples()]
# empirical-ratio (conformal-style) from dev rows vs TRUE demand, per category
k={cat:np.quantile(x.D_P_true/np.maximum(x.F_P,1e-9),0.95) for cat,x in g[dev].groupby("therapeutic_category")}
g["S_emp"]=[r.F_P*k[r.therapeutic_category] for r in g.itertuples()]
for name,m in [("development",dev),("holdout",~dev),("all",np.ones(len(g),bool))]:
    x=g[m]
    for lab,col in [("NB(c from observed data)","S_nb"),("empirical ratio (dev, vs true demand)","S_emp")]:
        svc=100*(x.D_P_true<=x[col]).mean(); cover=100*np.maximum(x[col]-x.D_P_true,0).sum()/x.D_P_true.sum(); ss=100*(x[col]-x.F_P).sum()/x.F_P.sum()
        print(f"{name:11s} {lab:40s} service={svc:5.1f}%  excess stock={cover:5.1f}% of demand  safety stock={ss:5.1f}% of forecast")
# service achieved vs nominal
for q in (0.8,0.9,0.95,0.99):
    s=np.array([U.nb_quantile(r.F_P,c[r.therapeutic_category],q) for r in g.itertuples()])
    print(f"nominal {q}: realised service vs TRUE demand  all={100*(g.D_P_true<=s).mean():.1f}%  dev={100*(g.D_P_true<=s)[dev].mean():.1f}%  holdout={100*(g.D_P_true<=s)[~dev].mean():.1f}%")
