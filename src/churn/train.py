"""Compare three models with cross-validation, tune the best one, evaluate once on the test set.

Run:  python -m churn.train
Writes metrics and figures to reports/.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from churn.data import load, split
from churn.features import build_preprocessor

SEED = 42
REPORTS = Path("reports")


def make_models(pos_weight: float) -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=SEED
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
            random_state=SEED, n_jobs=-1,
        ),
    }


def top_k_capture(y_true, scores, frac: float = 0.2) -> float:
    """Share of all churners found if we only call the riskiest `frac` of customers."""
    k = int(len(scores) * frac)
    top = np.argsort(scores)[::-1][:k]
    return float(np.asarray(y_true)[top].sum() / np.sum(y_true))


def test_metrics(y_true, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "f1": f1_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "churners_caught_in_top_20pct": top_k_capture(y_true, proba),
    }


def main():
    REPORTS.mkdir(exist_ok=True)
    df = load()
    X_train, X_test, y_train, y_test = split(df, seed=SEED)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"train {len(X_train)}  test {len(X_test)}  churn rate {y_train.mean():.3f}")

    # 1) 5-fold cross-validation on the training set only
    cv_results, pipelines = {}, {}
    for name, model in make_models(pos_weight).items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", model)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["roc_auc", "average_precision"])
        cv_results[name] = {
            "roc_auc": f"{scores['test_roc_auc'].mean():.3f} ± {scores['test_roc_auc'].std():.3f}",
            "pr_auc": f"{scores['test_average_precision'].mean():.3f} ± {scores['test_average_precision'].std():.3f}",
        }
        pipelines[name] = pipe
        print(name, cv_results[name])

    # 2) tune XGBoost (random search, still only on training data)
    search = RandomizedSearchCV(
        pipelines["xgboost"],
        {
            "model__n_estimators": randint(100, 800),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(2, 7),
            "model__min_child_weight": randint(1, 10),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__reg_lambda": loguniform(0.1, 10),
        },
        n_iter=40, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=1,
    )
    search.fit(X_train, y_train)
    print("tuned xgboost cv roc_auc", round(search.best_score_, 3), search.best_params_)
    pipelines["xgboost_tuned"] = search.best_estimator_
    cv_results["xgboost_tuned"] = {"roc_auc": f"{search.best_score_:.3f}", "pr_auc": None}

    # 3) fit everything on the full training set, evaluate once on the test set
    results, probas = {}, {}
    for name, pipe in pipelines.items():
        if name != "xgboost_tuned":
            pipe.fit(X_train, y_train)
        probas[name] = pipe.predict_proba(X_test)[:, 1]
        results[name] = {k: round(v, 3) for k, v in test_metrics(y_test, probas[name]).items()}
    print(pd.DataFrame(results).T)

    json.dump(
        {"cv": cv_results, "test": results, "xgboost_best_params": {k: float(v) for k, v in search.best_params_.items()}},
        open(REPORTS / "metrics.json", "w"), indent=2,
    )

    # ROC curves
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, proba in probas.items():
        RocCurveDisplay.from_predictions(y_test, proba, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_title("ROC curves on the test set")
    fig.tight_layout()
    fig.savefig(REPORTS / "roc_curves.png", dpi=150)

    # SHAP for the tuned model
    best = pipelines["xgboost_tuned"]
    X_test_t = pd.DataFrame(
        best.named_steps["prep"].transform(X_test),
        columns=best.named_steps["prep"].named_steps["columns"].get_feature_names_out(),
    )
    shap_values = shap.TreeExplainer(best.named_steps["model"]).shap_values(X_test_t)
    plt.figure()
    shap.summary_plot(shap_values, X_test_t, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(REPORTS / "shap_summary.png", dpi=150)

    importance = pd.Series(np.abs(shap_values).mean(axis=0), index=X_test_t.columns).sort_values(ascending=False)
    importance.head(15).round(4).to_csv(REPORTS / "top_features.csv", header=["mean_abs_shap"])
    print(importance.head(10))


if __name__ == "__main__":
    main()
