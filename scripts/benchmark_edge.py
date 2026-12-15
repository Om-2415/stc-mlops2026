"""Benchmark the edge models: size, single-row latency (mean, p95 over 1,000 predictions), F1 and recall.

usage (CPU-limited container, see Dockerfile.edge):
  docker build -f Dockerfile.edge -t ai4i-edge:0.1 .
  docker run --name ai4i-edge-bench --cpus=1 --memory=512m ai4i-edge:0.1
local: python scripts/benchmark_edge.py [--with-rf]
writes models/edge/benchmark.md and models/edge/benchmark.json
"""
import argparse
import json
import os
import pathlib
import platform
import sys
import time

import joblib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.edge import OUT, PATHS, load, onnx_proba, session  # noqa: E402

N_RUNS, WARMUP = 1000, 50


def limits() -> str:
    def read(p):
        try:
            return pathlib.Path(p).read_text().strip()
        except OSError:
            return "n/a"
    cpu = read("/sys/fs/cgroup/cpu.max")            # cgroup v2: "100000 100000" = 1 CPU
    mem = read("/sys/fs/cgroup/memory.max")         # bytes
    if cpu == "n/a":                                 # cgroup v1
        cpu = f'{read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")} {read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")}'
        mem = read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    parts = cpu.split()
    cpus = f"{int(parts[0]) / int(parts[1]):g} CPU" if len(parts) == 2 and parts[0].isdigit() else "unlimited"
    mem_s = f"{int(mem) / 2**20:.0f} MiB" if mem.isdigit() else mem
    return f"cgroup cpu.max={cpu} ({cpus}), memory.max={mem_s}, os.cpu_count={os.cpu_count()}, {platform.machine()}"


def latency_ms(predict_one, X: np.ndarray) -> tuple[float, float]:
    for i in range(WARMUP):
        predict_one(X[i % len(X)][None, :])
    times = []
    for i in range(N_RUNS):
        row = X[i % len(X)][None, :]
        t0 = time.perf_counter()
        predict_one(row)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times)), float(np.percentile(times, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-rf", action="store_true",
                    help="add the Day 2 random forest (server model) as a reference row")
    a = ap.parse_args()
    from sklearn.metrics import f1_score, recall_score

    meta = json.loads((OUT / "edge_meta.json").read_text())
    thr = meta["threshold"]
    Xt, yt = load("test")
    sk = joblib.load(PATHS["sklearn"])
    models = {
        "MLP scikit-learn (original)": (PATHS["sklearn"], lambda X: sk.predict_proba(X)[:, 1], thr),
    }
    for key, label in (("fp32", "MLP ONNX FP32"), ("int8", "MLP ONNX INT8 (dynamic)")):
        s = session(PATHS[key])
        models[label] = (PATHS[key], (lambda s: lambda X: onnx_proba(s, X))(s), thr)
    if a.with_rf:
        import pandas as pd
        import yaml

        from src.features import split_xy
        from src.model import build_model  # no MLflow needed in the edge image

        p = yaml.safe_load((ROOT / "params.yaml").read_text())["train"]
        X_tr, y_tr = split_xy(pd.read_csv(ROOT / "data" / "processed" / "train.csv"))
        rf = build_model(p["family"], p["hyperparams"], threshold=p["threshold"], seed=p["seed"]).fit(X_tr, y_tr)
        rf[-1].estimator_.n_jobs = 1
        rf_path = OUT / "rf_reference.joblib"
        joblib.dump(rf, rf_path)
        test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
        Xraw = test.drop(columns=["Machine failure"])
        rows = [Xraw.iloc[[i]] for i in range(N_RUNS)]
        p_all = rf.predict_proba(Xraw)[:, 1]
        rf_thr = p["threshold"]

    print(f"Benchmark environment: {limits()}")
    print(f"{N_RUNS} single-row predictions per model after {WARMUP} warm-up calls; test set {len(yt)} rows\n")
    head = "| Model | Size (KB) | Mean latency (ms) | p95 latency (ms) | F1 (failure) | Recall (failure) |"
    lines = [head, "|---|---:|---:|---:|---:|---:|"]
    results = []
    for name, (path, f, t) in models.items():
        mean, p95 = latency_ms(f, Xt)
        pred = (f(Xt) >= t).astype(int)
        r = {"model": name, "size_kb": round(path.stat().st_size / 1024, 1), "mean_ms": round(mean, 4),
             "p95_ms": round(p95, 4), "f1": round(f1_score(yt, pred), 3), "recall": round(recall_score(yt, pred), 3)}
        results.append(r)
    if a.with_rf:
        it = iter(range(10**9))
        mean, p95 = latency_ms(lambda X: rf.predict_proba(rows[next(it) % N_RUNS])[:, 1], Xt)
        pred = (p_all >= rf_thr).astype(int)
        results.append({"model": "Random forest, Day 2 champion recipe (server reference)",
                        "size_kb": round(rf_path.stat().st_size / 1024, 1), "mean_ms": round(mean, 4),
                        "p95_ms": round(p95, 4), "f1": round(f1_score(yt, pred), 3),
                        "recall": round(recall_score(yt, pred), 3)})
    for r in results:
        lines.append(f"| {r['model']} | {r['size_kb']:.1f} | {r['mean_ms']:.3f} | {r['p95_ms']:.3f} | "
                     f"{r['f1']:.3f} | {r['recall']:.3f} |")
    table = "\n".join(lines)
    print(table)
    (OUT / "benchmark.md").write_text(f"Environment: {limits()}\n\n{table}\n")
    summary = {"environment": limits(), "threshold": thr, "results": results}
    (OUT / "benchmark.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
