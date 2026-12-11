import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SAMPLE = ROOT / "data" / "sample"


@pytest.fixture(scope="session")
def catalog():
    return pd.read_csv(SAMPLE / "catalog.csv")


@pytest.fixture(scope="session")
def txn():
    return pd.read_csv(SAMPLE / "transactions.csv")


@pytest.fixture(scope="session")
def sample_root():
    return SAMPLE
