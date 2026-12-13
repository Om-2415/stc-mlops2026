"""Validate data/raw/ai4i2020.csv against the data contract and exit non-zero on bad data.

usage: python src/validate.py [path/to/file.csv]
"""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data" / "raw" / "ai4i2020.csv"

COLUMNS = ["UDI", "Product ID", "Type", "Air temperature [K]", "Process temperature [K]",
           "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Machine failure",
           "TWF", "HDF", "PWF", "OSF", "RNF"]
# Physical ranges for the milling machine (slightly wider than the observed min/max).
RANGES = {
    "Air temperature [K]": (295, 305),
    "Process temperature [K]": (305, 315),
    "Rotational speed [rpm]": (1000, 3000),
    "Torque [Nm]": (0, 80),
    "Tool wear [min]": (0, 260),
}


def check(df: pd.DataFrame) -> list[str]:
    """Return a list of contract violations; an empty list means the data is valid."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    errors = []
    nulls = int(df[COLUMNS].isna().sum().sum())
    if nulls:
        errors.append(f"{nulls} null values")
    if not df["Type"].isin(["L", "M", "H"]).all():
        errors.append("Type has values outside L, M, H")
    if not df["UDI"].is_unique:
        errors.append("UDI is not unique")
    for col, (lo, hi) in RANGES.items():
        bad = int((~df[col].between(lo, hi)).sum())
        if bad:
            errors.append(f"{col}: {bad} rows outside [{lo}, {hi}]")
    if not df["Machine failure"].isin([0, 1]).all():
        errors.append("Machine failure is not binary")
    rate = df["Machine failure"].mean()
    if not 0.01 <= rate <= 0.10:
        errors.append(f"failure rate {rate:.3%} outside [1%, 10%]")
    return errors


def validate(path=DEFAULT) -> int:
    df = pd.read_csv(path, encoding="utf-8-sig")
    errors = check(df)
    if errors:
        raise ValueError("VALIDATION FAILED\n" + "\n".join(f" - {e}" for e in errors))
    print(f"Validation passed: {len(df)} rows")
    return len(df)


if __name__ == "__main__":
    try:
        validate(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
    except ValueError as e:
        print(e)
        sys.exit(1)
