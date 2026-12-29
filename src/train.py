import json
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import METADATA_PATH, MODEL_PATH, MODELS_DIR, RANDOM_STATE
from src.preprocess import build_preprocessor, get_splits


def build_pipeline(params: dict, scale_pos_weight: float) -> Pipeline:
    model = XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", model),
        ]
    )


def find_best_threshold(y_true, y_probs) -> tuple[float, float]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (
        precisions[:-1] + recalls[:-1] + 1e-12
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def main():
    X_train, X_test, y_train, y_test = get_splits(test_size=0.2)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    mlflow.set_experiment("credit-card-fraud-detection")

    with mlflow.start_run(run_name="optuna-xgb-tuning"):
        mlflow.log_param("scale_pos_weight", round(scale_pos_weight, 2))

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 400),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            }
            with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
                pipe = build_pipeline(params, scale_pos_weight)
                scores = cross_val_score(
                    pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1
                )
                mean_score = float(scores.mean())
                mlflow.log_params(params)
                mlflow.log_metric("cv_pr_auc", mean_score)
                return mean_score

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=20, show_progress_bar=True)

        best_params = study.best_params
        final_pipe = build_pipeline(best_params, scale_pos_weight)
        oof_probs = cross_val_predict(
            final_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        best_threshold, best_oof_f1 = find_best_threshold(y_train, oof_probs)

        final_pipe.fit(X_train, y_train)
        test_probs = final_pipe.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= best_threshold).astype(int)

        pr_auc = average_precision_score(y_test, test_probs)
        roc_auc = roc_auc_score(y_test, test_probs)

        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metrics({
            "best_cv_pr_auc": float(study.best_value),
            "tuned_threshold": best_threshold,
            "oof_f1": best_oof_f1,
            "test_pr_auc": float(pr_auc),
            "test_roc_auc": float(roc_auc),
        })
        mlflow.sklearn.log_model(
            final_pipe,
            artifact_path="model",
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )

        print(f"\nTest PR-AUC:  {pr_auc:.4f} | Test ROC-AUC: {roc_auc:.4f}")
        print(f"Tuned threshold: {best_threshold:.4f} (OOF F1: {best_oof_f1:.4f})")
        print(classification_report(y_test, test_preds, digits=4))

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(final_pipe, MODEL_PATH)
        METADATA_PATH.write_text(json.dumps({
            "threshold": best_threshold,
            "test_pr_auc": float(pr_auc),
            "test_roc_auc": float(roc_auc),
            "best_params": best_params,
        }, indent=2))
        print(f"\nSaved model to {MODEL_PATH} and metadata to {METADATA_PATH}")


if __name__ == "__main__":
    main()