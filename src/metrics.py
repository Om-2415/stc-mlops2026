"""Prometheus metrics for the AI4I API (scraped by Prometheus from GET /metrics).

  ai4i_http_requests_total{method,path,status}      request count
  ai4i_http_request_duration_seconds{path}           latency histogram
  ai4i_predictions_total{label,model_version}        prediction count by predicted label
  ai4i_failure_probability                           histogram of predicted failure probability
                                                     (mean = rate(_sum) / rate(_count))
  ai4i_failure_probability_mean                      rolling mean of the last WINDOW predictions
  ai4i_input_value{feature}                          summary of each input reading (mean drift on the dashboard)
  ai4i_model_info{model_name,model_alias,model_version}  1 for the loaded model

The default registry is per process, so the monitoring stack runs uvicorn with one worker.
"""
from collections import deque

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    Summary,
    disable_created_metrics,
    generate_latest,
)

disable_created_metrics()  # drop the *_created series: they only clutter the dashboard queries

WINDOW = 100
KNOWN_PATHS = {"/predict", "/health", "/metrics"}

REQUESTS = Counter("ai4i_http_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram(
    "ai4i_http_request_duration_seconds", "HTTP request latency in seconds", ["path"],
    buckets=(0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0),
)
PREDICTIONS = Counter("ai4i_predictions_total", "Predictions by predicted label", ["label", "model_version"])
FAILURE_PROBA = Histogram(
    "ai4i_failure_probability", "Predicted failure probability",
    buckets=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
FAILURE_PROBA_MEAN = Gauge("ai4i_failure_probability_mean",
                           f"Mean failure probability over the last {WINDOW} predictions")
INPUTS = Summary("ai4i_input_value", "Input readings sent to /predict", ["feature"])
MODEL_INFO = Gauge("ai4i_model_info", "Loaded model", ["model_name", "model_alias", "model_version"])

_recent: deque = deque(maxlen=WINDOW)


def path_label(path: str) -> str:
    """Keep label cardinality bounded: unknown paths (scanners, typos) share one label."""
    return path if path in KNOWN_PATHS else "other"


def observe_request(method: str, path: str, status: int, seconds: float) -> None:
    p = path_label(path)
    REQUESTS.labels(method, p, str(status)).inc()
    LATENCY.labels(p).observe(seconds)


def observe_prediction(features: dict, proba: float, label: int, version: str) -> None:
    for name, value in features.items():
        INPUTS.labels(name).observe(value)
    PREDICTIONS.labels(str(label), version).inc()
    FAILURE_PROBA.observe(proba)
    _recent.append(proba)
    FAILURE_PROBA_MEAN.set(sum(_recent) / len(_recent))


def set_model(name: str, alias: str, version: str) -> None:
    MODEL_INFO.clear()
    MODEL_INFO.labels(name, alias, version).set(1)


def exposition() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
