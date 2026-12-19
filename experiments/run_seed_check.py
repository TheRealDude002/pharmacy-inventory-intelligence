"""Does the fast level-change detection hold up on worlds it was not developed on?

For each seed it generates a fresh synthetic world (different base volumes, noise and
outbreaks; the same scenario schedule), then runs, with the dataset folders redirected
by environment variables:

  1. the evaluation (also fits the dispersion used by the policy),
  2. the 25-origin backtest with the fast test off and on,
  3. the inventory simulation for three arms: original rule, new system without the
     fast test, new system with it.

    python experiments/run_seed_check.py WORKDIR 101 202

Each world takes about 15 minutes and 40 MB. Results are collected into
outputs/assessment/seed_check.csv (and printed).
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(root, args, log):
    env = dict(os.environ, PHARMACY_DATA_DIR=str(root / "data"), PHARMACY_OUTPUT_DIR=str(root / "outputs"),
               PYTHONPATH=str(ROOT))
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(args) + "\n")
        f.flush()
        subprocess.run([PY, "-B", *args], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def one_seed(work, seed):
    root = work / f"seed{seed}"
    (root / "outputs").mkdir(parents=True, exist_ok=True)
    log = root / "log.txt"
    if not (root / "data" / "inventory_daily.csv").exists():
        run(root, ["-m", "pharmacy_inventory.generator.generate", "--seed", str(seed),
                   "--data-dir", str(root / "data"), "--truth-dir", str(root / "data" / "ground_truth")], log)
    run(root, ["-m", "pharmacy_inventory.evaluate", "--models", "glm"], log)
    run(root, ["experiments/run_level_detection.py", "base", "final"], log)
    run(root, ["-m", "pharmacy_inventory.simulate", "--arms", "legacy", "glm_new", "glm_fast_new", "--jobs", "3"], log)
    run(root, ["experiments/analyze_simulation.py", "glm_new"], log)
    return collect(root, seed)


def collect(root, seed):
    bt = pd.read_csv(root / "outputs" / "assessment" / "run_level_detection.csv").set_index("variant")
    sm = pd.read_csv(root / "outputs" / "simulation" / "summary.csv").set_index("arm")
    df = pd.read_csv(root / "outputs" / "simulation" / "differences_vs_glm_new.csv")
    df = df[df.arm == "glm_fast_new"].set_index("metric")
    out = dict(seed=seed,
               err_base=bt.loc["base", "WAPE"], err_fast=bt.loc["final", "WAPE"],
               drop_pairs_base=bt.loc["base", "drop_pairs"], drop_pairs_fast=bt.loc["final", "drop_pairs"],
               other_base=bt.loc["base", "other_pairs"], other_fast=bt.loc["final", "other_pairs"],
               lt_base=bt.loc["base", "LT_err"], lt_fast=bt.loc["final", "LT_err"])
    for arm in ("legacy", "glm_new", "glm_fast_new"):
        out[f"stockout_days_{arm}"] = int(sm.loc[arm, "stockout_days"])
        out[f"fill_{arm}"] = sm.loc[arm, "fill"]
        out[f"inventory_{arm}"] = sm.loc[arm, "inventory"]
    for m in ("fill", "stockout", "inventory"):
        out[f"diff_{m}"] = df.loc[m, "diff"]
        out[f"diff_{m}_lo"] = df.loc[m, "lo"]
        out[f"diff_{m}_hi"] = df.loc[m, "hi"]
    return out


if __name__ == "__main__":
    work = Path(sys.argv[1])
    rows = []
    for s in sys.argv[2:]:
        rows.append(one_seed(work, int(s)))
        res = pd.DataFrame(rows)
        res.round(3).to_csv(ROOT / "outputs" / "assessment" / "seed_check.csv", index=False, lineterminator="\n")
        print(res.round(2).T.to_string(), flush=True)
