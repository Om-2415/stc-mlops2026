"""Monitoring: /metrics exposes request, latency, prediction and failure-probability metrics."""
import pytest
from fastapi.testclient import TestClient

from src import api

GOOD = {"type": "L", "air_temperature_k": 298.9, "process_temperature_k": 309.1,
        "rotational_speed_rpm": 1410, "torque_nm": 65.7, "tool_wear_min": 191}


@pytest.fixture(scope="module")
def client(model):
    api.STATE.update(model=api.single_threaded(model), version="test", alias="champion")
    with TestClient(api.app) as c:
        yield c


def value(text: str, name: str) -> float:
    """Sum every sample of a metric (all label sets) from the Prometheus text format."""
    return sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
               if line.startswith(name + "{") or line.startswith(name + " "))


def test_metrics_endpoint_counts_requests_predictions_and_rejections(client):
    before = client.get("/metrics").text
    assert client.post("/predict", json=GOOD).status_code == 200
    assert client.post("/predict", json={**GOOD, "torque_nm": 95}).status_code == 422
    after = client.get("/metrics")
    assert after.status_code == 200 and after.headers["content-type"].startswith("text/plain")
    t = after.text
    ok = 'ai4i_http_requests_total{method="POST",path="/predict",status="200"}'
    bad = 'ai4i_http_requests_total{method="POST",path="/predict",status="422"}'
    assert value(t, ok[:-1].split("{")[0]) > value(before, ok[:-1].split("{")[0])
    assert ok in t and bad in t                                   # 422s are counted too
    assert value(t, "ai4i_predictions_total") == value(before, "ai4i_predictions_total") + 1
    assert value(t, "ai4i_failure_probability_count") == value(before, "ai4i_failure_probability_count") + 1
    assert 0.0 <= value(t, "ai4i_failure_probability_mean") <= 1.0
    assert 'ai4i_input_value_count{feature="torque_nm"}' in t
    assert 'ai4i_http_request_duration_seconds_bucket{le="0.05",path="/predict"}' in t
    assert 'ai4i_model_info{model_alias="champion",model_name="ai4i-clf",model_version="test"} 1.0' in t


def test_unknown_paths_share_one_label(client):
    client.get("/wp-admin")
    assert 'path="other"' in client.get("/metrics").text
    assert "wp-admin" not in client.get("/metrics").text
