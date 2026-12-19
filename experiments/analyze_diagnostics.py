import sys, json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S = str(ROOT / "outputs" / "assessment")
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from pharmacy_inventory import config, data as D
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
ds=D.load()
model=sys.argv[1] if len(sys.argv)>1 else "glm"
d=pd.read_pickle(S+f"/daily_{model}.pkl")
d["cat"]=[ds.combos.loc[(l,m),"therapeutic_category"] for l,m in zip(d.location_id,d.medicine_id)]
d["lead"]=[int(ds.combos.loc[(l,m),"lead_time_days"]) for l,m in zip(d.location_id,d.medicine_id)]
d["ae_s"]=(d.f-d.lam_s).abs()
wape=lambda g: 100*g.ae_s.sum()/g.lam_s.sum()
bias=lambda g: 100*(g.f-g.lam_s).sum()/g.lam_s.sum()
print("== by horizon day (WAPE vs structural / bias)")
h=d.groupby(pd.cut(d.h,[0,3,7,14,21,30])).apply(lambda g: pd.Series(dict(WAPE=wape(g),bias=bias(g)))); print(h.round(2).T.to_string())
print("\n== by weekday of target")
print(d.groupby(d.date.dt.dayofweek).apply(lambda g: pd.Series(dict(WAPE=wape(g),bias=bias(g)))).round(2).T.to_string())
# regimes (vs TRUE demand, since the regime is about shocks)
d["regime"]="clean"
d.loc[d.ob>1.05,"regime"]="outbreak"
d.loc[d["drop"]!=1.0,"regime"]="demand drop"
d.loc[d.spike!=1.0,"regime"]="demand spike"
print("\n== by regime on the target day (error vs TRUE demand; bias = (f-true)/true)")
r=d.groupby("regime").apply(lambda g: pd.Series(dict(share_days=100*len(g)/len(d),WAPE_true=100*(g.f-g.true).abs().sum()/g.true.sum(),bias_true=100*(g.f-g.true).sum()/g.true.sum(),WAPE_struct=wape(g)))); print(r.round(1).to_string())
# window decomposition
ww=d.groupby(["origin","location_id","medicine_id"]).apply(lambda g: pd.Series(dict(
    F30=g.f.sum(),D30=g.true.sum(),L30=g.lam.sum(),S30=g.lam_s.sum(),
    FL=g.f.iloc[:int(g.lead.iloc[0])].sum(),DL=g.true.iloc[:int(g.lead.iloc[0])].sum(),LL=g.lam.iloc[:int(g.lead.iloc[0])].sum(),SL=g.lam_s.iloc[:int(g.lead.iloc[0])].sum(),
    cat=g.cat.iloc[0])))
for tag,(F,Dd,L,Ss) in {"30-day window":("F30","D30","L30","S30"),"lead-time window":("FL","DL","LL","SL")}.items():
    e_noise=ww[Dd]-ww[L]; e_shock=ww[L]-ww[Ss]; e_model=ww[Ss]-ww[F]; tot=ww[Dd]-ww[F]
    ss=lambda x:(x**2).sum()
    print(f"\n== squared-error decomposition, {tag}: total = noise + shock + model (shares of total SSE)")
    print({"total_rmse_pct_of_mean":round(100*np.sqrt((tot**2).mean())/ww[Dd].mean(),1),"noise":round(100*ss(e_noise)/ss(tot),1),"shock(outbreak+spike)":round(100*ss(e_shock)/ss(tot),1),"model error":round(100*ss(e_model)/ss(tot),1),
           "cross terms":round(100*(ss(tot)-ss(e_noise)-ss(e_shock)-ss(e_model))/ss(tot),1)})
# volume bucket, history, site, category
vol=d.groupby(["location_id","medicine_id"]).lam_s.mean()
d["vol"]=pd.qcut(d.set_index(["location_id","medicine_id"]).index.map(vol),4,labels=["lowest 25%","25-50%","50-75%","highest 25%"]).to_numpy()
print("\n== by volume quartile"); print(d.groupby("vol").apply(lambda g: pd.Series(dict(mean_units_day=g.lam_s.mean(),WAPE=wape(g),bias=bias(g)))).round(2).to_string())
fd=ds.combos["first_date"]; d["hlen"]=[(o-fd[(l,m)]).days+1 for o,l,m in zip(d.origin,d.location_id,d.medicine_id)]
print("\n== by history length at origin"); print(d.groupby(pd.cut(d["hlen"],[0,180,365,550,800])).apply(lambda g: pd.Series(dict(n_combo_origins=g.groupby(['origin','location_id','medicine_id']).ngroups,WAPE=wape(g),bias=bias(g)))).round(2).to_string())
print("\n== by category"); print(d.groupby("cat").apply(lambda g: pd.Series(dict(WAPE=wape(g),bias=bias(g)))).round(2).to_string())
print("\n== by site"); print(d.groupby("location_id").apply(lambda g: pd.Series(dict(WAPE=wape(g),bias=bias(g)))).round(2).to_string())
# worst combos and their scenarios
t=json.load(open(str(ROOT / "data" / "ground_truth" / "truth.json")))
c=d.groupby(["location_id","medicine_id"]).apply(lambda g: pd.Series(dict(WAPE=wape(g),bias=bias(g)))).sort_values("WAPE",ascending=False).head(7)
print("\n== worst combos and the scenarios touching them")
for (l,m),row in c.iterrows():
    sc=[(s["id"],s["kind"],s.get("start","")[:10],s.get("end","")[:10],s.get("factor",s.get("mult",""))) for s in t["scenarios"] if s["loc"]==l and s["med"]==m and s["kind"] in("demand_drop","demand_spike","intro")]
    print(l,m,round(row.WAPE,1),round(row.bias,1),sc)
# error by month of the target date, glm
print("\n== by target month"); print(d.groupby(d.date.dt.to_period("M")).apply(lambda g: pd.Series(dict(WAPE=wape(g),bias=bias(g)))).round(1).T.to_string())
