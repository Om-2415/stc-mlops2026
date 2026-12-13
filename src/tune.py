"""Optuna hyper-parameter search with every trial logged as a nested MLflow run.

Objective: maximise recall on the failure class, subject to precision >= 0.5 in every fold of
5-fold stratified cross-validation on the training set (the test set is never touched here).
Two model families are searched: random forest and histogram gradient boosting.

usage: python src/tune.py --trials 30
"""
import argparse
import json
import pathlib
import sys

import mlflow
import numpy as np
import optuna
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mlflow_utils import setup  # noqa: E402
from src.model import build_model, evaluate  # noqa: E402
from src.train import load_split, log_model  # noqa: E402

MIN_PRECISION = 0.5
SEED = 42


def suggest(trial: optuna.Trial):
    family = trial.suggest_categorical("family", ["random_forest", "hist_gradient_boosting"])
    if family == "random_forest":
        hp = {
            "n_estimators": trial.suggest_int("rf_n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("rf_max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("rf_min_samples_leaf", 1, 10),
            "max_features": trial.suggest_float("rf_max_features", 0.3, 1.0),
        }
    else:
        hp = {
            "learning_rate": trial.suggest_float("hgb_learning_rate", 0.02, 0.3, log=True),
            "max_iter": trial.suggest_int("hgb_max_iter", 100, 500, step=50),
            "max_leaf_nodes": trial.suggest_int("hgb_max_leaf_nodes", 8, 64),
            "min_samples_leaf": trial.suggest_int("hgb_min_samples_leaf", 5, 50),
            "l2_regularization": trial.suggest_float("hgb_l2_regularization", 1e-3, 10, log=True),
        }
    threshold = trial.suggest_float("threshold", 0.1, 0.9)
    return family, hp, threshold


def make_objective(X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def objective(trial):
        family, hp, threshold = suggest(trial)
        model = build_model(family, hp, threshold=threshold, seed=SEED)
        proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        pred = (proba >= threshold).astype(int)
        recall = recall_score(y, pred)
        precision = precision_score(y, pred, zero_division=0)
        # The constraint must hold in every fold, not only on average, so that it also holds on unseen
        # data. (A first run that checked only the pooled precision picked a model that sat at 0.52 in
        # CV and fell to 0.43 on the test set.)
        fold_precision = [precision_score(y.iloc[te], pred[te], zero_division=0) for _, te in cv.split(X, y)]
        min_fold_precision = min(fold_precision)
        feasible = min_fold_precision >= MIN_PRECISION
        # Infeasible trials score below every feasible one, but still rank by how close they got.
        score = recall if feasible else min_fold_precision - 1.0
        with mlflow.start_run(run_name=f"trial-{trial.number:02d}-{family}", nested=True):
            mlflow.set_tags({"family": family, "trial": trial.number, "feasible": str(feasible)})
            mlflow.log_params({"family": family, "threshold": round(threshold, 4), **hp})
            mlflow.log_metrics({
                "cv_recall": recall, "cv_precision": precision,
                "cv_f1": f1_score(y, pred), "cv_min_fold_precision": min_fold_precision, "objective": score,
            })
        trial.set_user_attr("hyperparams", hp)
        trial.set_user_attr("cv_precision", precision)
        trial.set_user_attr("cv_recall", recall)
        return score

    return objective


def main(n_trials: int = 30) -> str:
    setup()
    X_tr, y_tr = load_split("train")
    X_te, y_te = load_split("test")
    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name="ai4i-recall-at-p50")
    with mlflow.start_run(run_name="optuna-search") as parent:
        mlflow.set_tags({"stage": "search", "objective": "max recall s.t. precision>=0.5"})
        mlflow.log_params({"n_trials": n_trials, "min_precision": MIN_PRECISION, "cv_folds": 5})
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(make_objective(X_tr, y_tr), n_trials=n_trials, show_progress_bar=False)

        best = study.best_trial
        family, hp, threshold = best.params["family"], best.user_attrs["hyperparams"], best.params["threshold"]
        model = build_model(family, hp, threshold=threshold, seed=SEED).fit(X_tr, y_tr)
        test = evaluate(model, X_te, y_te)
        mlflow.set_tag("best_trial", best.number)
        best_params = {"family": family, "threshold": round(threshold, 4), **hp}
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metrics({"best_cv_recall": best.user_attrs["cv_recall"],
                            "best_cv_precision": best.user_attrs["cv_precision"],
                            **{f"test_{k}": v for k, v in test.items()}})
        log_model(model, X_te)
        for name, fig in plots(study).items():
            mlflow.log_figure(fig, f"plots/{name}.png")

    # Write the winner back to params.yaml so train.py and the Prefect flow rebuild the same model.
    params_path = ROOT / "params.yaml"
    params = yaml.safe_load(params_path.read_text())
    params["train"] = {"family": family, "threshold": round(float(threshold), 4),
                       "hyperparams": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v))
                                       for k, v in hp.items()},
                       "seed": SEED}
    params_path.write_text(yaml.safe_dump(params, sort_keys=False))
    summary = {"best_trial": best.number, "family": family, "threshold": threshold, "hyperparams": hp,
               "cv_recall": best.user_attrs["cv_recall"], "cv_precision": best.user_attrs["cv_precision"],
               "test": test, "search_run_id": parent.info.run_id}
    print(json.dumps(summary, indent=2, default=float))
    return parent.info.run_id


def plots(study):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    figs = {}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for fam, marker in [("random_forest", "o"), ("hist_gradient_boosting", "s")]:
        d = df[df["params_family"] == fam]
        ax.scatter(d["user_attrs_cv_precision"], d["user_attrs_cv_recall"], marker=marker, label=fam, alpha=0.8)
    ax.axvline(MIN_PRECISION, color="grey", ls="--", lw=1, label="precision = 0.5 constraint")
    b = study.best_trial
    ax.scatter([b.user_attrs["cv_precision"]], [b.user_attrs["cv_recall"]], s=200, facecolors="none",
               edgecolors="red", lw=2, label=f"best (trial {b.number})")
    ax.set_xlabel("CV precision (failure class)")
    ax.set_ylabel("CV recall (failure class)")
    ax.set_title("Optuna search: recall vs precision per trial")
    ax.legend(fontsize=8)
    fig.tight_layout()
    figs["search_scatter"] = fig

    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    ax2.scatter(df["params_threshold"], df["user_attrs_cv_recall"], c=df["user_attrs_cv_precision"], cmap="viridis")
    ax2.set_xlabel("decision threshold")
    ax2.set_ylabel("CV recall")
    ax2.set_title("Threshold vs recall (colour = precision)")
    fig2.colorbar(ax2.collections[0], ax=ax2, label="CV precision")
    fig2.tight_layout()
    figs["threshold_scatter"] = fig2
    return figs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    main(ap.parse_args().trials)
