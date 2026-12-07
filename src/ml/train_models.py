"""STEPS 7-12 & 14: Model Training, Cross-Validation, Tuning, Comparison, and Model Saving."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from xgboost import XGBClassifier

from src.data.preprocess import load_processed_splits
from src.ml.metrics import (
    evaluate_classifier,
    plot_comparison_confusion_matrices,
    plot_comparison_curves,
    plot_confusion_matrix,
    plot_feature_importance,
)
from src.ml.model_registry import save_model_bundle
from src.ml.pipelines import build_full_pipeline, get_transformed_feature_names
from src.utils.config import load_config, resolve_path


def _save_json(payload: dict[str, Any], out_path: Path) -> None:
    """Persist a dictionary to formatted JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _evaluate_pipeline(pipeline: Any, X: Any, y: Any) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run predictions and compute evaluation metrics on a split."""
    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1]
    return evaluate_classifier(y, y_pred, y_prob), y_pred, y_prob


def run_step7_logistic_regression(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    selected_engineered: list[str],
    base_numeric: list[str],
    categorical: list[str],
    random_state: int,
    results_dir: Path,
) -> dict[str, Any]:
    """STEP 7: Train and evaluate the baseline Logistic Regression classifier."""
    estimator = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    pipeline = build_full_pipeline(estimator, selected_engineered, base_numeric, categorical)
    pipeline.fit(X_train, y_train)

    train_metrics, _, _ = _evaluate_pipeline(pipeline, X_train, y_train)
    val_metrics, _, _ = _evaluate_pipeline(pipeline, X_val, y_val)

    cm_path = results_dir / "step7_logreg_confusion_matrix.png"
    plot_confusion_matrix(
        val_metrics["confusion_matrix"],
        "Step 7: Logistic Regression Validation Confusion Matrix",
        cm_path,
    )

    report = {
        "model": "LogisticRegression",
        "params": {"class_weight": "balanced", "max_iter": 1000, "random_state": random_state},
        "train_metrics": train_metrics,
        "validation_metrics": val_metrics,
        "confusion_matrix_plot": str(cm_path),
    }
    _save_json(report, results_dir / "step7_logistic_regression.json")
    return report


def run_step8_random_forest(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    selected_engineered: list[str],
    base_numeric: list[str],
    categorical: list[str],
    random_state: int,
    results_dir: Path,
) -> dict[str, Any]:
    """STEP 8: Train, tune, and analyze feature importance for Random Forest."""
    baseline_est = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    baseline_pipe = build_full_pipeline(baseline_est, selected_engineered, base_numeric, categorical)
    baseline_pipe.fit(X_train, y_train)
    baseline_val_metrics, _, _ = _evaluate_pipeline(baseline_pipe, X_val, y_val)

    tuned_est = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    tuned_pipe = build_full_pipeline(tuned_est, selected_engineered, base_numeric, categorical)
    tuned_pipe.fit(X_train, y_train)
    tuned_val_metrics, _, _ = _evaluate_pipeline(tuned_pipe, X_val, y_val)

    feature_names = get_transformed_feature_names(tuned_pipe)
    importances = tuned_pipe.named_steps["classifier"].feature_importances_
    fi_dict = {
        name: round(float(val), 6)
        for name, val in sorted(
            zip(feature_names, importances, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    fi_path = results_dir / "step8_rf_feature_importance.png"
    plot_feature_importance(
        feature_names=feature_names,
        importances=importances,
        title="Step 8: Random Forest Feature Importances",
        out_path=fi_path,
    )

    report = {
        "model": "RandomForestClassifier",
        "baseline_validation_metrics": baseline_val_metrics,
        "tuned_params": {
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
        },
        "tuned_validation_metrics": tuned_val_metrics,
        "feature_importances": fi_dict,
        "feature_importance_plot": str(fi_path),
    }
    _save_json(report, results_dir / "step8_random_forest.json")
    return report


def run_step9_xgboost(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    selected_engineered: list[str],
    base_numeric: list[str],
    categorical: list[str],
    random_state: int,
    results_dir: Path,
    prior_models_val: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """STEP 9: Train and evaluate XGBoost with train-derived scale_pos_weight."""
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(neg_count / pos_count, 4)

    baseline_est = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    baseline_pipe = build_full_pipeline(baseline_est, selected_engineered, base_numeric, categorical)
    baseline_pipe.fit(X_train, y_train)
    baseline_val_metrics, _, _ = _evaluate_pipeline(baseline_pipe, X_val, y_val)

    tuned_est = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    tuned_pipe = build_full_pipeline(tuned_est, selected_engineered, base_numeric, categorical)
    tuned_pipe.fit(X_train, y_train)
    tuned_val_metrics, _, _ = _evaluate_pipeline(tuned_pipe, X_val, y_val)

    report = {
        "model": "XGBClassifier",
        "train_scale_pos_weight": scale_pos_weight,
        "baseline_validation_metrics": baseline_val_metrics,
        "tuned_validation_metrics": tuned_val_metrics,
        "comparison_on_validation": {
            "LogisticRegression": prior_models_val["LogisticRegression"],
            "RandomForest": prior_models_val["RandomForest"],
            "XGBoost": tuned_val_metrics,
        },
    }
    _save_json(report, results_dir / "step9_xgboost.json")
    return report


def run_step10_cross_validation(
    X_train: Any,
    y_train: Any,
    selected_engineered: list[str],
    base_numeric: list[str],
    categorical: list[str],
    cv_folds: int,
    random_state: int,
    results_dir: Path,
) -> dict[str, Any]:
    """STEP 10: Perform StratifiedKFold cross-validation on training set only."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    candidates = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=random_state
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    cv_summary: dict[str, dict[str, dict[str, float]]] = {}
    for name, est in candidates.items():
        pipe = build_full_pipeline(est, selected_engineered, base_numeric, categorical)
        scores = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        cv_summary[name] = {}
        for metric_key in scoring:
            vals = scores[f"test_{metric_key}"]
            cv_summary[name][metric_key] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals, ddof=1)), 6),
            }

    report = {
        "cv_strategy": f"StratifiedKFold(n_splits={cv_folds}, shuffle=True, random_state={random_state})",
        "models": cv_summary,
    }
    _save_json(report, results_dir / "step10_cross_validation.json")
    return report


def run_step11_hyperparameter_optimization(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    selected_engineered: list[str],
    base_numeric: list[str],
    categorical: list[str],
    cv_folds: int,
    n_iter: int,
    scoring_metric: str,
    random_state: int,
    results_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """STEP 11: Optimize Logistic Regression, Random Forest, and XGBoost with RandomizedSearchCV."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    base_spw = float((y_train == 0).sum() / (y_train == 1).sum())

    search_specs: dict[str, tuple[Any, dict[str, Any], int]] = {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, random_state=random_state),
            {
                "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
                "classifier__class_weight": ["balanced", {0: 1, 1: 5}, {0: 1, 1: 10}, None],
                "classifier__solver": ["lbfgs", "liblinear"],
            },
            n_iter,
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=random_state, n_jobs=-1),
            {
                "classifier__n_estimators": [150, 250, 350, 450],
                "classifier__max_depth": [6, 10, 14, 18, None],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", "log2", 0.6, 0.8],
                "classifier__class_weight": ["balanced", "balanced_subsample", None],
            },
            n_iter,
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=random_state, n_jobs=-1),
            {
                "classifier__n_estimators": [150, 250, 350, 450],
                "classifier__max_depth": [3, 4, 5, 6, 8],
                "classifier__learning_rate": [0.02, 0.05, 0.08, 0.12, 0.2],
                "classifier__subsample": [0.7, 0.85, 1.0],
                "classifier__colsample_bytree": [0.7, 0.85, 1.0],
                "classifier__min_child_weight": [1, 2, 5],
                "classifier__reg_lambda": [0.5, 1.0, 2.0, 5.0],
                "classifier__scale_pos_weight": [
                    1.0,
                    round(base_spw * 0.25, 2),
                    round(base_spw * 0.5, 2),
                    round(base_spw, 2),
                ],
            },
            n_iter,
        ),
    }

    tuned_pipelines: dict[str, Any] = {}
    tuning_results: dict[str, Any] = {}

    for name, (est, param_dist, iter_count) in search_specs.items():
        pipe = build_full_pipeline(est, selected_engineered, base_numeric, categorical)
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=iter_count,
            scoring=scoring_metric,
            cv=skf,
            refit=True,
            random_state=random_state,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        val_metrics, _, _ = _evaluate_pipeline(best_pipe, X_val, y_val)

        clean_best_params = {
            k.replace("classifier__", ""): (
                v.item() if hasattr(v, "item") else v
            )
            for k, v in search.best_params_.items()
        }
        tuned_pipelines[name] = best_pipe
        tuning_results[name] = {
            "best_cv_score": round(float(search.best_score_), 6),
            "best_params": clean_best_params,
            "validation_metrics": val_metrics,
        }

    selected_model = max(
        tuning_results.keys(),
        key=lambda m: (
            tuning_results[m]["validation_metrics"]["pr_auc"],
            tuning_results[m]["validation_metrics"]["f1"],
        ),
    )

    report = {
        "search_method": "RandomizedSearchCV",
        "scoring": scoring_metric,
        "n_iter": n_iter,
        "cv_folds": cv_folds,
        "selection_criterion": "Validation PR-AUC (tie-breaker: Validation F1)",
        "selected_model": selected_model,
        "models": tuning_results,
    }
    _save_json(report, results_dir / "step11_hyperparameter_tuning.json")
    return report, tuned_pipelines, selected_model


def run_step12_model_comparison(
    tuned_pipelines: dict[str, Any],
    tuning_report: dict[str, Any],
    selected_model: str,
    X_test: Any,
    y_test: Any,
    results_dir: Path,
) -> dict[str, Any]:
    """STEP 12: Evaluate and compare all tuned models on the held-out test set."""
    test_metrics_by_model: dict[str, dict[str, Any]] = {}
    test_probs: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}

    for name, pipe in tuned_pipelines.items():
        metrics, preds, probs = _evaluate_pipeline(pipe, X_test, y_test)
        test_metrics_by_model[name] = metrics
        test_preds[name] = preds
        test_probs[name] = probs

    curves_path = results_dir / "step12_roc_pr_curves.png"
    cms_path = results_dir / "step12_confusion_matrices.png"
    plot_comparison_curves(test_probs, y_test, curves_path)
    plot_comparison_confusion_matrices(test_preds, y_test, cms_path)

    comparison = {
        "selected_model": selected_model,
        "validation_metrics": {
            name: tuning_report["models"][name]["validation_metrics"]
            for name in tuned_pipelines
        },
        "test_metrics": test_metrics_by_model,
        "plots": {
            "roc_pr_curves": str(curves_path),
            "confusion_matrices": str(cms_path),
        },
    }
    _save_json(comparison, results_dir / "step12_model_comparison.json")
    return comparison


def run_training_pipeline(config_path: Path | None = None) -> dict[str, Any]:
    """Execute Steps 7-12 and persist the selected versioned model bundle (Step 14)."""
    config = load_config(config_path)
    random_state = int(config["project"]["random_state"])
    cv_folds = int(config["modeling"]["cv_folds"])
    n_iter = int(config["modeling"]["n_iter"])
    scoring_metric = str(config["modeling"]["scoring"])
    model_version = str(config["modeling"]["model_version"])

    results_dir = resolve_path(config["paths"]["experiment_results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    fe_report_path = results_dir / "step6_feature_engineering_report.json"
    fe_report = json.loads(fe_report_path.read_text(encoding="utf-8"))
    selected_engineered = list(fe_report["selected_engineered_features"])
    base_numeric = list(config["preprocessing"]["numeric_features"])
    categorical = list(config["preprocessing"]["categorical_features"])

    X_train, X_val, X_test, y_train, y_val, y_test = load_processed_splits(config)

    step7 = run_step7_logistic_regression(
        X_train, y_train, X_val, y_val,
        selected_engineered, base_numeric, categorical, random_state, results_dir,
    )
    step8 = run_step8_random_forest(
        X_train, y_train, X_val, y_val,
        selected_engineered, base_numeric, categorical, random_state, results_dir,
    )
    step9 = run_step9_xgboost(
        X_train, y_train, X_val, y_val,
        selected_engineered, base_numeric, categorical, random_state, results_dir,
        prior_models_val={
            "LogisticRegression": step7["validation_metrics"],
            "RandomForest": step8["tuned_validation_metrics"],
        },
    )
    step10 = run_step10_cross_validation(
        X_train, y_train,
        selected_engineered, base_numeric, categorical, cv_folds, random_state, results_dir,
    )
    step11, tuned_pipelines, selected_model = run_step11_hyperparameter_optimization(
        X_train, y_train, X_val, y_val,
        selected_engineered, base_numeric, categorical,
        cv_folds, n_iter, scoring_metric, random_state, results_dir,
    )
    step12 = run_step12_model_comparison(
        tuned_pipelines, step11, selected_model, X_test, y_test, results_dir,
    )

    winning_pipeline = tuned_pipelines[selected_model]
    transformed_features = get_transformed_feature_names(winning_pipeline)

    feature_metadata = {
        "raw_input_features": list(config["dataset"]["feature_columns"]),
        "base_numeric_features": base_numeric,
        "categorical_features": categorical,
        "selected_engineered_features": selected_engineered,
        "transformed_feature_names": transformed_features,
        "target_column": config["dataset"]["target_column"],
        "excluded_columns": (
            list(config["dataset"]["id_columns"])
            + list(config["dataset"]["failure_mode_columns"])
        ),
    }
    evaluation_results = {
        "selected_model": selected_model,
        "cross_validation": step10["models"][selected_model],
        "validation_metrics": step11["models"][selected_model]["validation_metrics"],
        "test_metrics": step12["test_metrics"][selected_model],
        "all_models_test_comparison": step12["test_metrics"],
    }
    raw_csv_path = (
        resolve_path(config["paths"]["raw_data_dir"]) / config["dataset"]["raw_filename"]
    )
    version_dir = save_model_bundle(
        pipeline=winning_pipeline,
        model_name=selected_model,
        version=model_version,
        config=config,
        feature_metadata=feature_metadata,
        evaluation_results=evaluation_results,
        raw_csv_path=raw_csv_path,
        hyperparameters=step11["models"][selected_model]["best_params"],
    )

    print(f"Step 7 LogReg Val F1={step7['validation_metrics']['f1']:.4f}, PR-AUC={step7['validation_metrics']['pr_auc']:.4f}")
    print(f"Step 8 RF Tuned Val F1={step8['tuned_validation_metrics']['f1']:.4f}, PR-AUC={step8['tuned_validation_metrics']['pr_auc']:.4f}")
    print(f"Step 9 XGB Tuned Val F1={step9['tuned_validation_metrics']['f1']:.4f}, PR-AUC={step9['tuned_validation_metrics']['pr_auc']:.4f}")
    print(f"Step 11 Selected Winner (by Val PR-AUC): {selected_model}")
    print(f"Step 12 Test Metrics ({selected_model}): {step12['test_metrics'][selected_model]}")
    print(f"Step 14 Model Bundle Saved To: {version_dir}")

    return {
        "selected_model": selected_model,
        "version_dir": str(version_dir),
        "step12_comparison": step12,
    }


if __name__ == "__main__":
    run_training_pipeline()
