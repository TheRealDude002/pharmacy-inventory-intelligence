import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from pharmacy_inventory import config, data as D, backtest as B
from pharmacy_inventory.forecast import PanelForecaster
ds=D.load(); panel=D.observed_panel(ds); truth=D.load_ground_truth(); obs=D.uncensored_observations(panel)
origins=[o for o in config.BACKTEST_ORIGINS if pd.Timestamp("2025-03-02")<=o<=pd.Timestamp("2025-12-01")]
def run(win):
    if win is None: pf=PanelForecaster(obs,ds.combos); fn=lambda o,h: pf.forecast(o,h)
    else:
        def fn(o,h):
            pf=PanelForecaster(obs[obs.date>o-pd.Timedelta(days=win)],ds.combos); return pf.forecast(o,h)
    r=B.run(fn,ds,panel,origins,truth=truth); return r
for win in [None,365,300,250]:
    r=run(win); s=B.summarize(r); print(f"train window {win!s:5s}: WAPE_struct={s['WAPE_structural']:.2f} bias={s['Bias_structural']:+.2f} LT_err={s['LT_err_true']:.2f} n={s['n_forecasts']}",flush=True)
