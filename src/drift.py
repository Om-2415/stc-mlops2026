"""Drift simulation and drift scores shared by the replay script, the Evidently report and the trigger.

Windows (built from the held-out test split, deterministic):
  normal  = test rows 0..999, unchanged
  drifted = test rows 1000..1999 with torque +15% and air / process temperature +3 K
            (for example a worn spindle bearing plus a hot afternoon on the shop floor)
Reference = the training split, i.e. the data the deployed model learned from.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import SENSORS  # noqa: E402

DATA = ROOT / "data" / "processed"
WINDOWS = ROOT / "data" / "drift"
REPORTS = ROOT / "reports" / "drift"
FEATURES = ["Type"] + SENSORS          # the six raw inputs the API receives
TORQUE = "Torque [Nm]"
WINDOW_SIZE = 1000

# Retraining trigger rule (assignment 4, task 4)
PSI_LIMIT = 0.2
MAX_DRIFTED = 3


def apply_drift(df: pd.DataFrame, torque_factor=1.15, temp_shift_k=3.0) -> pd.DataFrame:
    out = df.copy()
    out[TORQUE] = (out[TORQUE] * torque_factor).round(1)
    out["Air temperature [K]"] = (out["Air temperature [K]"] + temp_shift_k).round(1)
    out["Process temperature [K]"] = (out["Process temperature [K]"] + temp_shift_k).round(1)
    return out


def make_window(name: str) -> pd.DataFrame:
    """Return (and cache in data/drift/<name>.csv) the 1,000-row 'normal' or 'drifted' window."""
    test = pd.read_csv(DATA / "test.csv")
    if name == "normal":
        win = test.iloc[:WINDOW_SIZE]
    elif name == "drifted":
        win = apply_drift(test.iloc[WINDOW_SIZE:2 * WINDOW_SIZE])
    else:
        raise ValueError(f"unknown window {name!r}; use 'normal' or 'drifted'")
    WINDOWS.mkdir(parents=True, exist_ok=True)
    win.to_csv(WINDOWS / f"{name}.csv", index=False)
    return win.reset_index(drop=True)


def load_window(name: str) -> pd.DataFrame:
    path = WINDOWS / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else make_window(name)


def reference() -> pd.DataFrame:
    return pd.read_csv(DATA / "train.csv")


def psi(ref, cur, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index with decile bins taken from the reference.

    PSI = sum((cur% - ref%) * ln(cur% / ref%)). Rule of thumb: < 0.1 stable, 0.1 to 0.2 moderate,
    > 0.2 significant shift.
    """
    ref, cur = np.asarray(ref, dtype=float), np.asarray(cur, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def evidently_drift(ref: pd.DataFrame, cur: pd.DataFrame):
    """Run Evidently's DataDriftPreset (+ PSI on torque). Returns (snapshot, per-feature table, drifted count)."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift
    from evidently.presets import DataDriftPreset

    dd = DataDefinition(numerical_columns=SENSORS, categorical_columns=["Type"])
    snap = Report([DataDriftPreset(), ValueDrift(column=TORQUE, method="psi")]).run(
        Dataset.from_pandas(cur[FEATURES], data_definition=dd),
        Dataset.from_pandas(ref[FEATURES], data_definition=dd),
    )
    rows, drifted, evidently_psi = [], None, None
    for m in snap.dict()["metrics"]:
        cfg = m["config"]
        if cfg["type"].endswith("DriftedColumnsCount"):
            drifted = int(m["value"]["count"])
        elif cfg["type"].endswith("ValueDrift") and cfg["method"] == "psi":
            evidently_psi = float(m["value"])
        elif cfg["type"].endswith("ValueDrift"):
            score, thr = float(m["value"]), float(cfg["threshold"])
            # Evidently: distance-type methods drift when score >= threshold, p-value methods when below
            is_p = "p_value" in cfg["method"] or "test" in cfg["method"].lower()
            rows.append({"feature": cfg["column"], "method": cfg["method"], "score": round(score, 4),
                         "threshold": thr, "drifted": bool(score < thr if is_p else score >= thr)})
    table = pd.DataFrame(rows)
    table["psi"] = [round(psi(ref[f], cur[f]), 4) if f != "Type" else None for f in table["feature"]]
    if drifted is None:
        drifted = int(table["drifted"].sum())
    return snap, table, drifted, evidently_psi


def decide(torque_psi: float, n_drifted: int) -> tuple[bool, list[str]]:
    """The retraining rule: PSI on torque > 0.2, or 3 or more features drifted."""
    reasons = []
    if torque_psi > PSI_LIMIT:
        reasons.append(f"PSI(torque) = {torque_psi:.3f} > {PSI_LIMIT}")
    if n_drifted >= MAX_DRIFTED:
        reasons.append(f"{n_drifted} features drifted >= {MAX_DRIFTED}")
    return bool(reasons), reasons
