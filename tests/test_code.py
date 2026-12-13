"""Code layer: unit tests for the preprocessing functions in src/features.py."""
import math

import pandas as pd
import pytest

from src.features import ENGINEERED, SENSORS, add_engineered, build_preprocessor


def raw_row(**overrides):
    row = {"UDI": 1, "Product ID": "M14860", "Type": "M", "Air temperature [K]": 298.1,
           "Process temperature [K]": 308.6, "Rotational speed [rpm]": 1551, "Torque [Nm]": 42.8,
           "Tool wear [min]": 10}
    row.update(overrides)
    return pd.DataFrame([row])


def test_add_engineered_computes_physics_features():
    out = add_engineered(raw_row())
    assert out["Power [W]"].iloc[0] == pytest.approx(42.8 * 1551 * 2 * math.pi / 60)
    assert out["Temp diff [K]"].iloc[0] == pytest.approx(10.5)
    assert out["Strain [min Nm]"].iloc[0] == pytest.approx(428.0)


def test_add_engineered_does_not_mutate_input():
    df = raw_row()
    add_engineered(df)
    assert list(df.columns) == ["UDI", "Product ID", "Type", *SENSORS]


def test_preprocessor_encodes_type_and_drops_ids():
    df = pd.concat([raw_row(Type=t, UDI=i, **{"Product ID": f"{t}{i}"}) for i, t in enumerate("LMH")])
    prep = build_preprocessor().fit(df)
    out = prep.transform(df)
    names = list(prep.named_steps["encode"].get_feature_names_out())
    assert names == ["Type", *SENSORS, *ENGINEERED]          # no UDI, no Product ID
    assert list(out[:, 0]) == [0.0, 1.0, 2.0]                  # L < M < H


def test_preprocessor_rejects_unknown_type():
    prep = build_preprocessor().fit(raw_row())
    with pytest.raises(ValueError):
        prep.transform(raw_row(Type="X"))
