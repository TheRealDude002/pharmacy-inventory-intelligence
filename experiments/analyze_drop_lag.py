import sys, json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S = str(ROOT / "outputs" / "assessment")
import numpy as np, pandas as pd
pd.set_option("display.width",250)
t=json.load(open(str(ROOT / "data" / "ground_truth" / "truth.json")))
d=pd.read_pickle(S+"/daily_glm.pkl")
drops=[s for s in t["scenarios"] if s["kind"]=="demand_drop"]
print("demand_drop scenarios:",[(s["id"],s["loc"],s["med"],s["start"][:10],s["end"][:10]) for s in drops])
rows=[]
for s in drops:
    g=d[(d.location_id==s["loc"])&(d.medicine_id==s["med"])]
    if g.empty: continue
    st=pd.Timestamp(s["start"])
    for o,gg in g.groupby("origin"):
        rows.append(dict(id=s["id"],origin_vs_start=(o-st).days,bias=100*(gg.f.sum()-gg.lam_s.sum())/gg.lam_s.sum()))
r=pd.DataFrame(rows)
r["bucket"]=pd.cut(r.origin_vs_start,[-400,-31,-1,14,30,60,120,400],labels=["before (>30d)","<=30d before","0-14d after","15-30d after","31-60d after","61-120d after","120d+ after"])
print("\nmean forecast bias (f vs structural, next 30 days) by origin position relative to the drop start")
print(r.groupby("bucket").bias.agg(["mean","count"]).round(1).T.to_string())
print("\nby scenario"); print(r.pivot_table(index="id",columns="bucket",values="bias",aggfunc="mean").round(0).to_string())
