import sys, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S = str(ROOT / "outputs" / "assessment")
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from pharmacy_inventory import config, data as D, backtest as B
import alternatives as alts
ds=D.load(); panel=D.observed_panel(ds); truth=D.load_ground_truth()
rows=[]
for lam in [1000.0, 5000.0, 20000.0]:
    t=time.time(); r=B.run(alts.glm_hier(ds,panel,lam=lam),ds,panel,config.BACKTEST_ORIGINS,truth=truth,label=f"hier_{int(lam)}"); rows.append(r)
    s=B.summarize(r); print(f"hier lam={lam:7.0f} {time.time()-t:4.0f}s WAPE_s={s['WAPE_structural']:.2f} bias={s['Bias_structural']:+.2f} LT={s['LT_err_true']:.2f} M={s['Month_err_true']:.2f}",flush=True)
pd.concat(rows).to_pickle(S+"/hier_rows.pkl")
# stress: only one year of training data
o2=[o for o in config.BACKTEST_ORIGINS if pd.Timestamp("2025-03-02")<=o<=pd.Timestamp("2025-12-01")]
obs=D.uncensored_observations(panel)
from pharmacy_inventory.forecast import PanelForecaster
def glm_win(win):
    def fn(o,h):
        return PanelForecaster(obs[obs.date>o-pd.Timedelta(days=win)],ds.combos).forecast(o,h)
    return fn
for win in [365,300]:
    s=B.summarize(B.run(glm_win(win),ds,panel,o2,truth=truth)); print(f"STRESS window {win}  plain glm : WAPE_s={s['WAPE_structural']:.2f} LT={s['LT_err_true']:.2f}",flush=True)
    for lam in [5000.0,20000.0]:
        s=B.summarize(B.run(alts.glm_hier(ds,panel,lam=lam,window=win),ds,panel,o2,truth=truth)); print(f"STRESS window {win}  hier {lam:6.0f}: WAPE_s={s['WAPE_structural']:.2f} LT={s['LT_err_true']:.2f}",flush=True)
print("DONE")
