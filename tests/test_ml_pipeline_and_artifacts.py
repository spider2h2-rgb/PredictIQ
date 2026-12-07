"""Tests for Phase 1 Steps 7-14 (Modeling, Comparison, SHAP, Saving, and Inference)."""

import json

import pytest

from src.ml.predict import PredictIQPredictor
from src.utils.config import load_config, resolve_path


def test_steps_7_to_12_reports_and_plots_exist() -> None:
    """Verify modeling reports, comparison metrics, and plots exist with valid metric ranges."""
    config = load_config()
    results_dir = resolve_path(config["paths"]["experiment_results_dir"])

    expected_jsons = [
        "step7_logistic_regression.json",
        "step8_random_forest.json",
        "step9_xgboost.json",
        "step10_cross_validation.json",
        "step11_hyperparameter_tuning.json",
        "step12_model_comparison.json",
    ]
    for filename in expected_jsons:
        assert (results_dir / filename).is_file(), f"Missing report: {filename}"

    expected_plots = [
        "step7_logreg_confusion_matrix.png",
        "step8_rf_feature_importance.png",
        "step12_roc_pr_curves.png",
        "step12_confusion_matrices.png",
    ]
    for plot_name in expected_plots:
        plot_path = results_dir / plot_name
        assert plot_path.is_file(), f"Missing plot: {plot_name}"
        assert plot_path.stat().st_size > 0

    comparison = json.loads((results_dir / "step12_model_comparison.json").read_text(encoding="utf-8"))
    assert comparison["selected_model"] in {"LogisticRegression", "RandomForest", "XGBoost"}

    for model_name in ("LogisticRegression", "RandomForest", "XGBoost"):
        metrics = comparison["test_metrics"][model_name]
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"):
            assert 0.0 <= metrics[key] <= 1.0
        cm = metrics["confusion_matrix"]
        assert sum(sum(row) for row in cm) == 1500


def test_step13_shap_artifacts_exist() -> None:
    """Verify SHAP summary JSON and all 4 global/local explanation plots exist."""
    config = load_config()
    results_dir = resolve_path(config["paths"]["experiment_results_dir"])
    shap_summary_path = results_dir / "step13_shap_summary.json"
    assert shap_summary_path.is_file()

    shap_summary = json.loads(shap_summary_path.read_text(encoding="utf-8"))
    assert len(shap_summary["global_feature_importance"]) > 0
    assert "failure_case" in shap_summary["local_explanations"]
    assert "normal_case" in shap_summary["local_explanations"]

    shap_dir = results_dir / "shap"
    for plot_name in (
        "shap_global_importance.png",
        "shap_summary_beeswarm.png",
        "shap_local_failure.png",
        "shap_local_normal.png",
    ):
        plot_path = shap_dir / plot_name
        assert plot_path.is_file(), f"Missing SHAP plot: {plot_path}"
        assert plot_path.stat().st_size > 0


def test_step14_versioned_bundle_and_predictor() -> None:
    """Verify versioned model artifacts exist and PredictIQPredictor scores valid/invalid inputs properly."""
    config = load_config()
    version = str(config["modeling"]["model_version"])
    version_dir = resolve_path(config["paths"]["models_dir"]) / f"v{version}"

    for fname in (
        "full_pipeline.joblib",
        "preprocessing_pipeline.joblib",
        "model.joblib",
        "feature_metadata.json",
        "model_config.json",
        "evaluation_results.json",
        "model_version.json",
    ):
        assert (version_dir / fname).is_file(), f"Missing saved artifact: {fname}"

    predictor = PredictIQPredictor(version=version)
    outputs = predictor.predict(
        [
            {
                "Type": "M",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 10,
            },
            {
                "Type": "L",
                "Air temperature [K]": 303.2,
                "Process temperature [K]": 311.5,
                "Rotational speed [rpm]": 1320,
                "Torque [Nm]": 65.4,
                "Tool wear [min]": 225,
            },
        ]
    )
    assert len(outputs) == 2
    for res in outputs:
        assert res["prediction"] in (0, 1)
        assert 0.0 <= res["failure_probability"] <= 1.0
        assert res["risk_level"] in ("LOW", "MEDIUM", "HIGH")
        assert res["model_version"] == version

    with pytest.raises(ValueError):
        predictor.predict({"Type": "M", "Torque [Nm]": 40.0})
