"""Prefect flow: validate -> prepare -> train -> register (and score with the champion).

usage: prefect server start                     # optional, for the UI on http://127.0.0.1:4200
       python src/flow.py
"""
import pathlib
import sys

from prefect import flow, get_run_logger, task

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import prepare as prepare_mod  # noqa: E402
from src import register as register_mod  # noqa: E402
from src import train as train_mod  # noqa: E402
from src import validate as validate_mod  # noqa: E402
from src.mlflow_utils import setup  # noqa: E402


@task(name="validate", retries=0)
def validate_task() -> int:
    return validate_mod.validate(validate_mod.DEFAULT)


@task(name="prepare")
def prepare_task() -> str:
    return str(prepare_mod.prepare())


@task(name="train")
def train_task() -> str:
    return train_mod.main(run_name="prefect-train")


@task(name="register")
def register_task(run_id: str) -> dict:
    return register_mod.register(run_id)


@task(name="score-champion")
def score_task() -> int:
    return len(register_mod.score_champion())


@flow(name="ai4i-train-register", log_prints=True)
def pipeline():
    log = get_run_logger()
    setup()
    rows = validate_task()
    log.info(f"validated {rows} raw rows")
    prepare_task()
    run_id = train_task()
    result = register_task(run_id)
    log.info(f"registry result: {result}")
    score_task()
    return result


if __name__ == "__main__":
    pipeline()
