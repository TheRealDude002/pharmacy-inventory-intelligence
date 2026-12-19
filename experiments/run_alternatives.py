import sys, time, warnings, pickle; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S = str(ROOT / "outputs" / "assessment")
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from pharmacy_inventory import config, data as D, backtest as B
import alternatives as alts
ds=D.load(); panel=D.observed_panel(ds); truth=D.load_ground_truth()
O=config.BACKTEST_ORIGINS
glm=alts.cached(alts.glm_variant(ds,panel))
wd=alts.cached(B.weekday_profile_forecaster(panel)); leg=alts.cached(B.legacy_forecaster(ds))
g=alts.GBM(ds,panel); gbm=alts.cached(g.forecaster())
gbm_noly=alts.cached(alts.GBM(ds,panel,with_ly=False).forecaster())
models={
 "glm":glm,
 "glm_plain":alts.glm_variant(ds,panel,surge_z=1e9,shift_max_count=0,level_prior_units=1e12),
 "glm_nosurge":alts.glm_variant(ds,panel,surge_z=1e9),
 "glm_noshift":alts.glm_variant(ds,panel,shift_max_count=0),
 "glm_nolevel":alts.glm_variant(ds,panel,level_prior_units=1e12),
 "glm_zerofill":alts.glm_zerofill(ds,panel),
 "glm_nopool":alts.glm_nopool(ds,panel),
 "glm_h1":alts.glm_variant(ds,panel,n_harmonics=1),
 "glm_h2":alts.glm_variant(ds,panel,n_harmonics=2),
 "glm_h4":alts.glm_variant(ds,panel,n_harmonics=4),
 "gbm":gbm, "gbm_no_lastyear":gbm_noly,
 "snaive364":alts.snaive364(panel), "tsb":alts.tsb(panel),
 "weekday56":wd, "flat28":B.flat_forecaster(panel), "legacy":leg,
 "ens_glm_gbm":alts.blend([glm,gbm]), "ens_glm_wd56":alts.blend([glm,wd]),"ens_glm_legacy":alts.blend([glm,leg]),
 "oracle":B.oracle_forecaster(truth,"expected_demand_structural"),
}
rows=[]
for n,f in models.items():
    t=time.time(); r=B.run(f,ds,panel,O,truth=truth,label=n); rows.append(r)
    s=B.summarize(r); print(f"{n:16s} {time.time()-t:6.0f}s WAPE_s={s['WAPE_structural']:.2f} bias={s['Bias_structural']:+.2f} LT={s['LT_err_true']:.2f} M={s['Month_err_true']:.2f}",flush=True)
    pd.concat(rows,ignore_index=True).to_pickle(S+"/exp_rows.pkl")

# daily-level table for diagnostics
tt=truth.set_index(["location_id","medicine_id","date"]).sort_index()
pn=panel.set_index(["location_id","medicine_id","date"])[["dispensed","censored"]].sort_index()
for name,fn in [("glm",glm),("gbm",gbm)]:
    out=[]
    for o in O:
        hz=pd.date_range(o+pd.Timedelta(days=1),periods=30); fcs=fn(o,hz)
        for key,f in fcs.items():
            a=pn.loc[key].reindex(hz); b=tt.loc[key].reindex(hz)
            df=pd.DataFrame(dict(model=name,origin=o,location_id=key[0],medicine_id=key[1],h=np.arange(1,31),date=hz,f=np.asarray(f,float),
                 dispensed=a["dispensed"].to_numpy(),censored=a["censored"].to_numpy(),lam=b["expected_demand"].to_numpy(),
                 lam_s=b["expected_demand_structural"].to_numpy(),true=b["true_demand"].to_numpy(),
                 ob=b["outbreak_factor"].to_numpy(),drop=b["drop_factor"].to_numpy(),spike=b["spike_factor"].to_numpy()))
            out.append(df)
    pd.concat(out,ignore_index=True).to_pickle(S+f"/daily_{name}.pkl"); print("daily",name,flush=True)
print("DONE",flush=True)
