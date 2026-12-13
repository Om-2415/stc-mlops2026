"""Model factory and metrics shared by train.py, tune.py and the tests."""
import pathlib
import sys

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import Pipeline

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import build_preprocessor  # noqa: E402

FAMILIES = ("random_forest", "hist_gradient_boosting")


def build_model(family: str, params: dict, threshold: float = 0.5, seed: int = 42) -> Pipeline:
    """Raw AI4I rows -> preprocessing -> classifier with a fixed decision threshold."""
    if family == "random_forest":
        clf = RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1, **params)
    elif family == "hist_gradient_boosting":
        clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, **params)
    else:
        raise ValueError(f"unknown model family {family!r}; choose from {FAMILIES}")
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", FixedThresholdClassifier(clf, threshold=threshold, response_method="predict_proba")),
    ])


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict:
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "recall_failure": recall_score(y, pred),
        "precision_failure": precision_score(y, pred, zero_division=0),
        "f1_failure": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "alarms": int(pred.sum()),
    }
