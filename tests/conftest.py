import pathlib
import sys

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import split_xy  # noqa: E402
from src.prepare import OUT, RAW, prepare  # noqa: E402


@pytest.fixture(scope="session")
def processed():
    """Processed train/test frames; built from the raw CSV if they are missing."""
    if not (OUT / "train.csv").exists():
        if not RAW.exists():
            pytest.skip("raw data missing: run python scripts/get_data.py")
        prepare()
    return pd.read_csv(OUT / "train.csv"), pd.read_csv(OUT / "test.csv")


@pytest.fixture(scope="session")
def model(processed):
    """The model configured in params.yaml (the Optuna winner), fitted on the training split."""
    from src.train import fit_from_params

    fitted, _ = fit_from_params()
    return fitted


@pytest.fixture(scope="session")
def test_xy(processed):
    return split_xy(processed[1])
