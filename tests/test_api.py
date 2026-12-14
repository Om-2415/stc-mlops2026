"""API tests: the registered model is replaced by the params.yaml model, so no MLflow server is needed."""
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


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_version"] == "test"


def test_predict_returns_probability_label_and_version(client, model):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["predicted_label"] in (0, 1)
    assert body["model_version"] == "test" and r.headers["X-Model-Version"] == "test"
    # Same answer as the pipeline itself.
    X = api.MachineReading(**GOOD).to_frame()
    assert body["predicted_label"] == int(model.predict(X)[0])


@pytest.mark.parametrize("field,value", [
    ("air_temperature_k", 25.0),        # Celsius instead of Kelvin (Day 1 "unit change" break)
    ("torque_nm", 95.0),                # above the 80 Nm contract limit
    ("rotational_speed_rpm", 500),      # below 1000 rpm
    ("tool_wear_min", -1),              # negative wear
    ("type", "X"),                      # unknown machine type
])
def test_out_of_range_inputs_get_422(client, field, value):
    r = client.post("/predict", json={**GOOD, field: value})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"][-1] == field


def test_missing_extra_and_inconsistent_fields_get_422(client):
    assert client.post("/predict", json={k: v for k, v in GOOD.items() if k != "torque_nm"}).status_code == 422
    assert client.post("/predict", json={**GOOD, "udi": 1}).status_code == 422
    assert client.post("/predict", json={**GOOD, "process_temperature_k": 305.0,
                                         "air_temperature_k": 305.0}).status_code == 422
