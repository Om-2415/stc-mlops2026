"""Retraining trigger: fires when PSI on torque > 0.2 or when 3 or more features drift.

usage: python src/retrain_trigger.py --window normal    # expect OK
       python src/retrain_trigger.py --window drifted   # expect RETRAINING TRIGGERED
       python src/retrain_trigger.py --window drifted --retrain   # stretch: also start the Prefect flow
                                                                  # (needs the MLflow server on :5000)
Every decision is appended to reports/drift/trigger_log.jsonl (the audit trail for the incident note).
Exit code: 0 = no action, 10 = triggered (so cron or CI can branch on it with --exit-code).
"""
import argparse
import datetime as dt
import json
import pathlib
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.drift import (  # noqa: E402
    MAX_DRIFTED,
    PSI_LIMIT,
    REPORTS,
    TORQUE,
    decide,
    evidently_drift,
    load_window,
    psi,
    reference,
)

warnings.filterwarnings("ignore")


def check(window: str) -> dict:
    ref, cur = reference(), load_window(window)
    _, table, n_drifted, ev_psi = evidently_drift(ref, cur)
    torque_psi = psi(ref[TORQUE], cur[TORQUE])
    fired, reasons = decide(torque_psi, n_drifted)
    return {"time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "window": window,
            "rows": len(cur), "psi_torque": round(torque_psi, 4), "evidently_psi_torque": round(ev_psi, 4),
            "drifted_features": n_drifted,
            "drifted": [r["feature"] for r in table.to_dict("records") if r["drifted"]],
            "fired": fired, "reasons": reasons}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="drifted", choices=["normal", "drifted"])
    ap.add_argument("--retrain", action="store_true", help="run the Day 2 Prefect flow when the trigger fires")
    ap.add_argument("--exit-code", action="store_true", help="exit 10 when the trigger fires")
    a = ap.parse_args()

    r = check(a.window)
    print(f"[trigger] window={r['window']} rows={r['rows']}  rule: PSI(torque) > {PSI_LIMIT} "
          f"or drifted features >= {MAX_DRIFTED}")
    print(f"[trigger] PSI(torque) = {r['psi_torque']:.3f} (Evidently {r['evidently_psi_torque']:.3f})   "
          f"drifted features = {r['drifted_features']} {r['drifted']}")
    if r["fired"]:
        print("[trigger] *** RETRAINING TRIGGERED *** " + "; ".join(r["reasons"]))
    else:
        print("[trigger] OK: no significant drift, no action")
    REPORTS.mkdir(parents=True, exist_ok=True)
    with open(REPORTS / "trigger_log.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")

    if r["fired"] and a.retrain:
        from src.flow import pipeline  # Day 2 flow: validate -> prepare -> train -> register
        print("[trigger] starting Prefect flow ai4i-train-register ...")
        result = pipeline()
        print(f"[trigger] retraining finished: {result}")
    if r["fired"] and a.exit_code:
        sys.exit(10)


if __name__ == "__main__":
    main()
