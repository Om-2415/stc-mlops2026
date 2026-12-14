"""Send N prediction requests through the canary router and count which model served each one.

usage: python scripts/canary_check.py --n 600 [--url http://localhost:8080]
Writes loadtest/results/canary_requests.csv (one row per request) and prints the split.
"""
import argparse
import collections
import csv
import json
import pathlib
import random
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "loadtest" / "results" / "canary_requests.csv"


def reading(rng: random.Random) -> dict:
    air = rng.uniform(296, 304)
    return {"type": rng.choice("LLLLLMMMH"), "air_temperature_k": round(air, 1),
            "process_temperature_k": round(min(max(air + rng.uniform(8, 12), 305.5), 314.9), 1),
            "rotational_speed_rpm": rng.randint(1200, 2800), "torque_nm": round(rng.uniform(5, 75), 1),
            "tool_wear_min": rng.randint(0, 250)}


def main(n: int, url: str):
    rng = random.Random(42)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter()
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["request", "model_alias", "model_version", "failure_probability", "predicted_label"])
        for i in range(1, n + 1):
            req = urllib.request.Request(f"{url}/predict", data=json.dumps(reading(rng)).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                body = json.load(r)
            key = (body["model_alias"], body["model_version"])
            counts[key] += 1
            w.writerow([i, *key, round(body["failure_probability"], 4), body["predicted_label"]])
    print(f"{n} requests through {url}")
    print(f"{'model_alias':<12}{'version':>8}{'requests':>10}{'share':>8}")
    for (alias, version), c in sorted(counts.items()):
        print(f"{alias:<12}{version:>8}{c:>10}{c / n:>8.1%}")
    print(f"per-request log: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--url", default="http://localhost:8080")
    a = ap.parse_args()
    main(a.n, a.url)
