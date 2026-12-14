"""Train a challenger (the champion's recipe with a different max_depth), register it as a new
version of ai4i-clf and give it the alias @challenger. The @champion alias is not touched.

usage: python src/challenger.py                 # max_depth 12 (champion uses params.yaml, 7)
       python src/challenger.py --max-depth 4
"""
import argparse
import copy
import pathlib
import sys

import mlflow
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mlflow_utils import ALIAS, MODEL_NAME, setup  # noqa: E402
from src.model import build_model, evaluate  # noqa: E402
from src.train import load_split, log_model  # noqa: E402

CHALLENGER = "challenger"


def main(max_depth: int) -> int:
    setup()
    p = copy.deepcopy(yaml.safe_load((ROOT / "params.yaml").read_text())["train"])
    champion_depth = p["hyperparams"].get("max_depth")
    p["hyperparams"]["max_depth"] = max_depth
    X_tr, y_tr = load_split("train")
    X_te, y_te = load_split("test")
    model = build_model(p["family"], p["hyperparams"], threshold=p["threshold"], seed=p["seed"]).fit(X_tr, y_tr)
    metrics = evaluate(model, X_te, y_te)

    with mlflow.start_run(run_name=f"challenger-max_depth-{max_depth}") as run:
        mlflow.set_tags({"family": p["family"], "role": CHALLENGER})
        mlflow.log_params({"family": p["family"], "threshold": p["threshold"], **p["hyperparams"]})
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        log_model(model, X_te)

    client = mlflow.MlflowClient()
    mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME)
    for k, val in {"test_recall": f"{metrics['recall_failure']:.6f}",
                   "test_precision": f"{metrics['precision_failure']:.6f}",
                   "max_depth": str(max_depth), "role": CHALLENGER}.items():
        client.set_model_version_tag(MODEL_NAME, mv.version, k, val)
    note = f"Challenger: champion recipe with max_depth {max_depth} instead of {champion_depth}."
    client.update_model_version(MODEL_NAME, mv.version, description=note)
    client.set_registered_model_alias(MODEL_NAME, CHALLENGER, mv.version)

    champ = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    print(f"registered {MODEL_NAME} v{mv.version} as @{CHALLENGER} (max_depth={max_depth})")
    print(f"{'alias':<12}{'version':>8}{'max_depth':>10}{'recall':>8}{'precision':>10}")
    print(f"{'@' + ALIAS:<12}{champ.version:>8}{str(champion_depth):>10}"
          f"{float(champ.tags.get('test_recall', 'nan')):>8.3f}{float(champ.tags.get('test_precision', 'nan')):>10.3f}")
    print(f"{'@' + CHALLENGER:<12}{mv.version:>8}{max_depth:>10}"
          f"{metrics['recall_failure']:>8.3f}{metrics['precision_failure']:>10.3f}")
    return int(mv.version)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-depth", type=int, default=12)
    main(ap.parse_args().max_depth)
