Environment: cgroup cpu.max=100000 100000 (1 CPU), memory.max=512 MiB, os.cpu_count=15, aarch64

| Model | Size (KB) | Mean latency (ms) | p95 latency (ms) | F1 (failure) | Recall (failure) |
|---|---:|---:|---:|---:|---:|
| MLP scikit-learn (original) | 56.1 | 0.079 | 0.086 | 0.663 | 0.853 |
| MLP ONNX FP32 | 12.3 | 0.004 | 0.004 | 0.663 | 0.853 |
| MLP ONNX INT8 (dynamic) | 6.9 | 0.005 | 0.005 | 0.637 | 0.838 |
| Random forest, Day 2 champion recipe (server reference) | 2698.9 | 6.539 | 6.750 | 0.659 | 0.897 |
