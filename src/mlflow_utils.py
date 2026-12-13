"""MLflow connection settings shared by every script."""
import os

import mlflow

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT = "ai4i-failure"
MODEL_NAME = "ai4i-clf"
ALIAS = "champion"


def setup():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    return TRACKING_URI
