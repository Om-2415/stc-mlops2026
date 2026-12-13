"""Feature definitions and preprocessing shared by training, tuning, the flow and the tests.

The model is an sklearn Pipeline that takes *raw* AI4I rows (UDI, Product ID, Type letter, sensors)
and does all preprocessing itself, so the registered model can score data straight from the plant.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

TARGET = "Machine failure"
ID_COLS = ["UDI", "Product ID"]
# Failure-mode columns describe the failure itself: using them as features is target leakage.
LEAKY = ["TWF", "HDF", "PWF", "OSF", "RNF"]
TYPE_ORDER = ["L", "M", "H"]
SENSORS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
RAW_FEATURES = ["Type"] + SENSORS
ENGINEERED = ["Power [W]", "Temp diff [K]", "Strain [min Nm]"]


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Add physics-based features. Returns a new frame; the input is not modified.

    Power [W]       = torque * angular speed  (power failures happen outside 3,500 to 9,000 W)
    Temp diff [K]   = process - air temperature (heat-dissipation failures happen below 8.6 K)
    Strain [min Nm] = tool wear * torque       (overstrain failures happen above 11,000 to 13,000)
    """
    out = df.copy()
    out["Power [W]"] = out["Torque [Nm]"] * out["Rotational speed [rpm]"] * 2 * np.pi / 60
    out["Temp diff [K]"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["Strain [min Nm]"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out


def build_preprocessor() -> ColumnTransformer:
    """Raw rows -> numeric feature matrix. Identifier columns (UDI, Product ID) are dropped."""
    encode = ColumnTransformer(
        [
            ("type", OrdinalEncoder(categories=[TYPE_ORDER]), ["Type"]),
            ("num", "passthrough", SENSORS + ENGINEERED),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("engineer", FunctionTransformer(add_engineered, validate=False)),
        ("encode", encode),
    ])


def split_xy(df: pd.DataFrame):
    """Split a processed frame into X (raw feature columns plus ids) and y."""
    return df.drop(columns=[TARGET]), df[TARGET]
