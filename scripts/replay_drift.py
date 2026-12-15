"""Replay a 1,000-row window against the API so the Grafana dashboard shows normal traffic, then drift.

usage: python scripts/replay_drift.py --window normal     # 1,000 unchanged test rows
       python scripts/replay_drift.py --window drifted    # 1,000 rows, torque +15%, temperatures +3 K
options: --url http://localhost:8000  --rps 10  (about 100 s per window at 10 requests/second)
Rows outside the Day 1 data contract get a 422 from the API; they are counted, not hidden.
"""
import argparse
import collections
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.drift import make_window  # noqa: E402

FIELDS = {"Type": "type", "Air temperature [K]": "air_temperature_k",
          "Process temperature [K]": "process_temperature_k", "Rotational speed [rpm]": "rotational_speed_rpm",
          "Torque [Nm]": "torque_nm", "Tool wear [min]": "tool_wear_min"}


def post(url: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True, choices=["normal", "drifted"])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--rps", type=float, default=10.0)
    a = ap.parse_args()

    win = make_window(a.window)
    status, alarms, probas = collections.Counter(), 0, []
    t_start = time.time()
    for i, row in enumerate(win.to_dict("records")):
        t0 = time.time()
        code, body = post(f"{a.url}/predict", {FIELDS[k]: row[k] for k in FIELDS})
        status[code] += 1
        if code == 200:
            alarms += body["predicted_label"]
            probas.append(body["failure_probability"])
        if (i + 1) % 200 == 0:
            print(f"  {a.window}: {i + 1}/{len(win)} sent  status={dict(status)}", flush=True)
        time.sleep(max(0.0, 1 / a.rps - (time.time() - t0)))
    ok = status[200]
    print(f"[replay] window={a.window} rows={len(win)} in {time.time() - t_start:.0f}s  "
          f"200={ok}  422={status[422]}  other={len(win) - ok - status[422]}")
    if ok:
        print(f"[replay] alarms={alarms} ({alarms / ok:.1%} of scored rows)  "
              f"mean failure probability={sum(probas) / ok:.3f}  "
              f"actual failures in window={int(win['Machine failure'].sum())}")


if __name__ == "__main__":
    main()
