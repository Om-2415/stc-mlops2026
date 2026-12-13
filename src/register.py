"""Register a logged model as ai4i-clf, promote it to @champion if it passes the gate,
then load models:/ai4i-clf@champion back and score five test rows.

usage: python src/register.py <run_id>      # run that logged a model under artifact path "model"
       python src/register.py               # defaults to the best finished optuna-search run
"""
import pathlib
import sys

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mlflow_utils import ALIAS, EXPERIMENT, MODEL_NAME, setup  # noqa: E402
from src.train import load_split  # noqa: E402

# Promotion gate, the same thresholds the model tests use.
MIN_RECALL = 0.80
MIN_PRECISION = 0.50


def best_search_run() -> str:
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string="tags.stage = 'search' and attributes.status = 'FINISHED'",
        order_by=["metrics.test_recall_failure DESC"], max_results=1,
    )
    if runs.empty:
        raise SystemExit("no finished optuna-search run found; run src/tune.py first")
    return runs.iloc[0]["run_id"]


def register(run_id: str) -> dict:
    client = mlflow.MlflowClient()
    metrics = client.get_run(run_id).data.metrics
    recall, precision = metrics["test_recall_failure"], metrics["test_precision_failure"]
    mv = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    client.set_model_version_tag(MODEL_NAME, mv.version, "test_recall", f"{recall:.6f}")
    client.set_model_version_tag(MODEL_NAME, mv.version, "test_precision", f"{precision:.6f}")

    try:
        current = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
        current_recall = float(current.tags.get("test_recall", 0))
    except MlflowException:
        current, current_recall = None, -1.0

    passes = recall >= MIN_RECALL and precision >= MIN_PRECISION
    promote = passes and round(recall, 6) >= current_recall
    if promote:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, mv.version)
        client.set_model_version_tag(MODEL_NAME, mv.version, "validation_status", "approved")
    else:
        client.set_model_version_tag(MODEL_NAME, mv.version, "validation_status", "rejected")
    print(f"registered {MODEL_NAME} v{mv.version} (recall={recall:.3f}, precision={precision:.3f}); "
          f"{'promoted to @' + ALIAS if promote else 'kept current @' + ALIAS}")
    return {"version": int(mv.version), "promoted": promote, "recall": recall, "precision": precision}


def score_champion(n: int = 5) -> pd.DataFrame:
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    X_te, y_te = load_split("test")
    # Take a mix of failures and normal cycles so the five rows are informative.
    idx = list(y_te[y_te == 1].index[:2]) + list(y_te[y_te == 0].index[:3])
    rows = X_te.loc[idx]
    out = rows[["UDI", "Product ID", "Type", "Torque [Nm]", "Tool wear [min]"]].copy()
    out["actual"] = y_te.loc[idx].values
    out["predicted"] = model.predict(rows)
    print(f"models:/{MODEL_NAME}@{ALIAS} scored {n} test rows:")
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    setup()
    register(sys.argv[1] if len(sys.argv) > 1 else best_search_run())
    score_champion()
