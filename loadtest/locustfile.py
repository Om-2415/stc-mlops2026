"""Locust load test for the AI4I API: every simulated user posts valid machine readings.

usage (one level):  locust -f loadtest/locustfile.py --host http://localhost:8000 \
                        --headless -u 50 -r 50 -t 2m --csv loadtest/results/u50 --html loadtest/results/u50.html
all three levels:   bash loadtest/run_load.sh
"""
import random

from locust import HttpUser, between, task


def reading() -> dict:
    air = random.uniform(296, 304)
    return {
        "type": random.choice("LLLLLMMMH"),  # roughly the 50/30/20 mix in the dataset
        "air_temperature_k": round(air, 1),
        "process_temperature_k": round(min(max(air + random.uniform(8, 12), 305.5), 314.9), 1),
        "rotational_speed_rpm": random.randint(1200, 2800),
        "torque_nm": round(random.uniform(5, 75), 1),
        "tool_wear_min": random.randint(0, 250),
    }


class PlantSensor(HttpUser):
    # Each simulated machine sends about one reading per second.
    wait_time = between(0.5, 1.5)

    @task
    def predict(self):
        with self.client.post("/predict", json=reading(), name="/predict", catch_response=True) as r:
            if r.status_code != 200 or "failure_probability" not in r.json():
                r.failure(f"status {r.status_code}")
