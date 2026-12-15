"""FastAPI service for the AI4I failure classifier.

At start-up it loads models:/<MODEL_NAME>@<MODEL_ALIAS> (default models:/ai4i-clf@champion) from the
MLflow registry and serves:
  GET  /health   -> liveness plus which model version is loaded
  POST /predict  -> failure probability, predicted label and model version for one machine reading
  GET  /metrics  -> Prometheus metrics (src/metrics.py): requests, latency, predictions by label,
                    mean failure probability and the input readings (for drift panels)

Requests are validated against the Day 1 data contract (src/validate.py RANGES): out-of-range values,
an unknown machine Type, unknown fields or process temperature <= air temperature get a 422.

usage: uvicorn src.api:app --host 0.0.0.0 --port 8000
env:   MLFLOW_TRACKING_URI (default http://127.0.0.1:5000), MODEL_NAME, MODEL_ALIAS
"""
import logging
import os
import pathlib
import sys
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, Request, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import metrics  # noqa: E402
from src.validate import RANGES  # noqa: E402  (Day 1 data contract)

MODEL_NAME = os.environ.get("MODEL_NAME", "ai4i-clf")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("ai4i.api")


def _between(col: str):
    lo, hi = RANGES[col]
    return Field(ge=lo, le=hi, description=f"{col}, allowed range [{lo}, {hi}]")


class MachineReading(BaseModel):
    """One milling-machine cycle, in the units of the AI4I dataset."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "type": "L", "air_temperature_k": 298.9, "process_temperature_k": 309.1,
        "rotational_speed_rpm": 1410, "torque_nm": 65.7, "tool_wear_min": 191}]})

    type: Literal["L", "M", "H"]
    air_temperature_k: Annotated[float, _between("Air temperature [K]")]
    process_temperature_k: Annotated[float, _between("Process temperature [K]")]
    rotational_speed_rpm: Annotated[float, _between("Rotational speed [rpm]")]
    torque_nm: Annotated[float, _between("Torque [Nm]")]
    tool_wear_min: Annotated[float, _between("Tool wear [min]")]

    @model_validator(mode="after")
    def process_hotter_than_air(self):
        if self.process_temperature_k <= self.air_temperature_k:
            raise ValueError("process_temperature_k must be greater than air_temperature_k")
        return self

    def to_frame(self) -> pd.DataFrame:
        """Raw AI4I row, exactly as the registered pipeline was trained on (ids are dropped by it)."""
        return pd.DataFrame([{
            "UDI": 0, "Product ID": "api",
            "Type": self.type,
            "Air temperature [K]": self.air_temperature_k,
            "Process temperature [K]": self.process_temperature_k,
            "Rotational speed [rpm]": self.rotational_speed_rpm,
            "Torque [Nm]": self.torque_nm,
            "Tool wear [min]": self.tool_wear_min,
        }])


class Prediction(BaseModel):
    failure_probability: float
    predicted_label: int
    threshold: float
    model_name: str
    model_alias: str
    model_version: str


def load_registered(name: str = MODEL_NAME, alias: str = MODEL_ALIAS):
    """Load models:/<name>@<alias> and return (sklearn pipeline, version string)."""
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    version = mlflow.MlflowClient().get_model_version_by_alias(name, alias).version
    model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
    return model, str(version)


def single_threaded(model):
    """Predicting one row with n_jobs=-1 spends more time starting threads than predicting."""
    est = getattr(model[-1], "estimator_", None)
    if est is not None and hasattr(est, "n_jobs"):
        est.n_jobs = 1
    return model


STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "model" not in STATE:  # tests inject a model before start-up
        model, version = load_registered()
        STATE.update(model=single_threaded(model), version=version, alias=MODEL_ALIAS)
    STATE["loaded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    metrics.set_model(MODEL_NAME, STATE["alias"], STATE["version"])
    log.info("loaded models:/%s@%s version=%s", MODEL_NAME, STATE["alias"], STATE["version"])
    yield
    STATE.clear()


app = FastAPI(title="AI4I failure prediction API", version="0.2", lifespan=lifespan)


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    """Count every request and time it, including the 422s that never reach the model."""
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        metrics.observe_request(request.method, request.url.path, status, time.perf_counter() - t0)


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    body, content_type = metrics.exposition()
    return Response(body, media_type=content_type)


@app.get("/health")
def health():
    return {"status": "ok", "model_name": MODEL_NAME, "model_alias": STATE["alias"],
            "model_version": STATE["version"], "loaded_at": STATE["loaded_at"]}


@app.post("/predict", response_model=Prediction)
def predict(reading: MachineReading, response: Response):
    t0 = time.perf_counter()
    model = STATE["model"]
    X = reading.to_frame()
    threshold = float(getattr(model[-1], "threshold", 0.5))
    proba = float(model.predict_proba(X)[0, 1])
    label = int(proba >= threshold)  # same rule as FixedThresholdClassifier.predict, one pass
    ms = (time.perf_counter() - t0) * 1000
    metrics.observe_prediction(reading.model_dump(exclude={"type"}), proba, label, STATE["version"])
    response.headers["X-Model-Version"] = STATE["version"]
    response.headers["X-Model-Alias"] = STATE["alias"]
    # One line per request: which model served it. Used as canary evidence.
    log.info("served model=%s alias=%s version=%s proba=%.4f label=%d latency_ms=%.1f",
             MODEL_NAME, STATE["alias"], STATE["version"], proba, label, ms)
    return Prediction(failure_probability=proba, predicted_label=label,
                      threshold=threshold,
                      model_name=MODEL_NAME, model_alias=STATE["alias"], model_version=STATE["version"])
