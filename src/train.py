"""Train the failure classifier configured in params.yaml and log it to MLflow.

usage: mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000
       python src/train.py            # logs a run to experiment ai4i-failure
"""
import json
import pathlib
import sys

import mlflow
import pandas as pd
import yaml
from mlflow.models import infer_signature

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import split_xy  # noqa: E402
from src.mlflow_utils import setup  # noqa: E402
from src.model import build_model, evaluate  # noqa: E402

DATA = ROOT / "data" / "processed"
TRUSTED_TYPES = ["sklearn.tree._tree.Tree", "src.features.add_engineered"]


def load_split(name: str):
    return split_xy(pd.read_csv(DATA / f"{name}.csv"))


def fit_from_params(params: dict | None = None):
    """Fit the model described by the `train` section of params.yaml (no MLflow)."""
    p = params or yaml.safe_load((ROOT / "params.yaml").read_text())["train"]
    X_tr, y_tr = load_split("train")
    model = build_model(p["family"], p["hyperparams"], threshold=p["threshold"], seed=p["seed"])
    return model.fit(X_tr, y_tr), p


def log_model(model, X_example):
    sig = infer_signature(X_example, model.predict(X_example))
    return mlflow.sklearn.log_model(
        model, name="model", signature=sig, input_example=X_example.head(5),
        code_paths=[str(ROOT / "src")],
        # MLflow 3 saves sklearn models with skops; these are the two types our pipeline adds.
        skops_trusted_types=TRUSTED_TYPES,
    )


def main(run_name: str = "train") -> str:
    setup()
    model, p = fit_from_params()
    X_te, y_te = load_split("test")
    metrics = evaluate(model, X_te, y_te)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("family", p["family"])
        mlflow.log_params({"family": p["family"], "threshold": p["threshold"], **p["hyperparams"]})
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        log_model(model, X_te)
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"run_id={run.info.run_id}")
    return run.info.run_id


if __name__ == "__main__":
    main()
