# STC-MLOps2026 Template Repository

**Machine Learning Operations (MLOps) for Industrial Deployment**
5-Day Online Short Term Program, 11 to 15 December 2026
School of Computer Science Engineering & Technology (SCSET), Bennett University, in collaboration with the University of Essex, UK. Technology partner: Airimation Technologies.

All labs and assignments this week build **one project**: predicting milling-machine failure from the
[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
(UCI Machine Learning Repository, 10,000 machine cycles, target `Machine failure`).

## Today's lab (Day 1): Break the Model

Open the notebook in Google Colab, no installation needed:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gtiiitl-ship-it/stc-mlops2026-template/blob/main/notebooks/day1_break_the_model.ipynb)

Or open `notebooks/day1_break_the_model.ipynb` in your own set-up (below).

## Set-up (choose one)

**Option 1: GitHub Codespaces (recommended, nothing to install)**
1. Click **Use this template → Create a new repository** to make your own copy (you need it for the assignments).
2. In your copy, click **Code → Codespaces → Create codespace on main**.
3. Wait for set-up to finish: it installs `requirements.txt` and downloads the dataset automatically.

**Option 2: Your laptop (Python 3.11)**
```bash
git clone <your copy of this repository>
cd <repository folder>
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/get_data.py
```

**Option 3: Google Colab**
Use the Colab button above for the Day 1 lab. For the assignments you will also need Git and DVC, so Option 1 or 2 is better.

**Check that everything works** (post a screenshot of this in the program WhatsApp group):
```bash
python --version
git --version
dvc --version
mlflow --version
python src/validate.py
```

## What is in this repository

| Path | Purpose |
|---|---|
| `notebooks/day1_break_the_model.ipynb` | Day 1 guided lab |
| `scripts/get_data.py` | Downloads the dataset into `data/raw/ai4i2020.csv` |
| `src/validate.py` | Starter data checks (Assignment 1: rebuild with Great Expectations) |
| `src/prepare.py` | Stratified train/test split into `data/processed/` |
| `src/train.py` | Baseline classifier (Assignment 1: add MLflow logging) |
| `params.yaml` | Parameters used by `prepare` and `train` |
| `.devcontainer/` | Codespaces configuration (Python 3.11) |

The dataset is **not** committed to Git on purpose: in Assignment 1 you will version it with DVC (`dvc add data/raw/ai4i2020.csv`).
More starter files (Docker, monitoring stack, sample maintenance documents) will be added later in the week, before the sessions that need them.

## Dataset credit

S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications", Third International Conference on Artificial Intelligence for Industries (AI4I), 2020.
AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, licensed under CC BY 4.0.

## Contact

Program Coordinators: Dr. Gaurav Tripathi (Bennett University) and Dr. Vishal Krishna Singh (University of Essex, UK).
Questions during the program: the program WhatsApp group or the daily Q&A hour.

## Assignment 2: tuned, registered and tested model with CI

```bash
pip install -r requirements.txt
python scripts/get_data.py && python src/validate.py && python src/prepare.py

# 1. Tracking server (SQLite backend), UI on http://127.0.0.1:5000
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000
python src/train.py                  # one run in experiment ai4i-failure

# 2. Optuna search: 30 nested runs, max recall s.t. precision >= 0.5 in every CV fold
python src/tune.py --trials 30       # writes the winner back to params.yaml

# 3. Registry: ai4i-clf, alias champion, score five test rows from models:/ai4i-clf@champion
python src/register.py

# 4. Prefect flow: validate -> prepare -> train -> register -> score
prefect server start                 # optional UI on http://127.0.0.1:4200
python src/flow.py

# 5. Tests and lint (CI runs the same on every push and pull request)
ruff check src tests
pytest -v
```

| Path | Purpose |
|---|---|
| `src/features.py` | Feature engineering and preprocessing (inside the model pipeline) |
| `src/model.py` | Model factory (random forest / histogram gradient boosting + decision threshold) and metrics |
| `src/tune.py` | Optuna search logged as nested MLflow runs |
| `src/register.py` | Registry, champion promotion gate, scoring with `models:/ai4i-clf@champion` |
| `src/flow.py` | Prefect flow |
| `tests/` | Code, data and model tests |
| `.github/workflows/ci.yml` | Lint + tests on every push and pull request, then a Docker build |
| `Dockerfile` | Training image |

## Assignment 3: serve, load-test and canary-release the model

```bash
pip install -r requirements.txt

# MLflow server: allow the containers to reach it as host.docker.internal
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000 \
  --allowed-hosts "localhost:5000,127.0.0.1:5000,host.docker.internal:5000"

# 1. API (local): GET /health, POST /predict, Swagger on http://localhost:8000/docs
uvicorn src.api:app --port 8000

# 2. Container
docker build -f Dockerfile.api -t ai4i-api:0.1 .
docker run --rm -p 8000:8000 -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
  -v "$PWD/mlartifacts:$PWD/mlartifacts:ro" ai4i-api:0.1

# 3. Load test at 10, 50 and 100 users, 2 minutes each
bash loadtest/run_load.sh

# 4. Challenger: max_depth 12, registered as ai4i-clf@challenger
python src/challenger.py

# 5. Canary: Nginx sends 90% to @champion and 10% to @challenger
export MLARTIFACTS="$PWD/mlartifacts"
docker compose -f deploy/docker-compose.canary.yml up -d
python scripts/canary_check.py --n 600
```

| Path | Purpose |
|---|---|
| `src/api.py` | FastAPI service: loads `models:/ai4i-clf@champion`, validates input against the data contract |
| `Dockerfile.api`, `requirements-api.txt` | Serving image `ai4i-api:0.1` |
| `loadtest/` | Locust test, runner script and results |
| `src/challenger.py` | Registers a second version with alias `challenger` |
| `deploy/` | Docker Compose + Nginx weighted route for the 90/10 canary |
| `scripts/canary_check.py`, `scripts/load_table.py` | Canary split count and load-test table |
| `docs/rollout_plan.md` | Staged rollout plan with rollback thresholds |
| `tests/test_api.py` | API and input-validation tests |

## Assignment 4: monitoring, drift and an edge model

```bash
pip install -r requirements.txt            # adds prometheus-client, evidently, onnx, onnxruntime, skl2onnx

# Part A: monitoring (MLflow server running on :5000 as in Assignment 3)
docker compose -f monitoring/docker-compose.yml up -d --build    # API :8000, Prometheus :9090, Grafana :3000
python scripts/replay_drift.py --window normal                     # 1,000 normal test rows
python scripts/replay_drift.py --window drifted                    # 1,000 rows: torque +15%, temperatures +3 K
python src/drift_report.py                                         # Evidently report -> reports/drift/
python src/retrain_trigger.py --window normal                      # OK
python src/retrain_trigger.py --window drifted                     # RETRAINING TRIGGERED (add --retrain for the Prefect flow)

# Part B: edge model
python src/edge.py                                                 # MLP -> ONNX FP32 (parity check) -> INT8
docker build -f Dockerfile.edge -t ai4i-edge:0.1 .
docker run --name ai4i-edge-bench --cpus=1 --memory=512m ai4i-edge:0.1   # size, latency, F1, recall
```
