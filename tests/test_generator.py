"""The dataset is reproducible from its seed: regenerating gives the shipped CSVs."""
import subprocess
import sys

import pandas as pd
import pytest

from pharmacy_inventory import config


@pytest.mark.slow
def test_generator_reproduces_the_shipped_dataset(tmp_path):
    subprocess.run([sys.executable, "-m", "pharmacy_inventory.generator.generate",
                    "--data-dir", str(tmp_path / "d"), "--truth-dir", str(tmp_path / "t")],
                   check=True, cwd=config.ROOT_DIR, capture_output=True)
    for name in ("inventory_daily", "batch_summary", "demand_daily"):
        new = pd.read_csv(tmp_path / "d" / f"{name}.csv")
        old = pd.read_csv(config.DATA_DIR / f"{name}.csv")
        assert new.equals(old), name
    new = pd.read_csv(tmp_path / "t" / "ground_truth_daily.csv.gz")
    assert new.equals(pd.read_csv(config.GROUND_TRUTH_FILE))
