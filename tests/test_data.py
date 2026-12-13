"""Data layer: schema and range tests on data/processed/{train,test}.csv."""
import pandas as pd
import pytest

from src.features import LEAKY, RAW_FEATURES, TARGET
from src.validate import RANGES

EXPECTED_COLUMNS = ["UDI", "Product ID", *RAW_FEATURES, TARGET]


def test_processed_schema(processed):
    for df in processed:
        assert list(df.columns) == EXPECTED_COLUMNS
        assert not set(LEAKY) & set(df.columns), "failure-mode columns leak the target"
        assert df.notna().all().all()
        assert set(df["Type"].unique()) <= {"L", "M", "H"}
        assert set(df[TARGET].unique()) <= {0, 1}
        for col in RANGES:
            assert pd.api.types.is_numeric_dtype(df[col]), col


@pytest.mark.parametrize("col", list(RANGES))
def test_processed_ranges(processed, col):
    lo, hi = RANGES[col]
    for df in processed:
        assert df[col].between(lo, hi).all(), f"{col} outside [{lo}, {hi}]"


def test_split_is_stratified_and_disjoint(processed):
    train, test = processed
    assert len(train) == 8000 and len(test) == 2000
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.005
    assert not set(train["UDI"]) & set(test["UDI"]), "a machine cycle is in both train and test"
