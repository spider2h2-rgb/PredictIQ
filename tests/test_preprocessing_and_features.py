"""Tests for Phase 1 Steps 5 (Preprocessing) and 6 (Feature Engineering)."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import build_preprocessor, load_processed_splits
from src.features.engineer import SensorFeatureEngineer
from src.utils.config import load_config, resolve_path


def test_processed_splits_stratified_and_leak_free() -> None:
    """Verify exact 7000/1500/1500 split sizes, stratification, and zero leakage columns."""
    config = load_config()
    X_train, X_val, X_test, y_train, y_val, y_test = load_processed_splits(config)

    assert len(X_train) == 7000
    assert len(X_val) == 1500
    assert len(X_test) == 1500

    expected_features = set(config["dataset"]["feature_columns"])
    assert set(X_train.columns) == expected_features
    for forbidden in ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", "Machine failure"]:
        assert forbidden not in X_train.columns

    # Failure rate should stay close to ~3.39% across all splits
    assert abs(float(y_train.mean()) - float(y_val.mean())) < 0.005
    assert abs(float(y_train.mean()) - float(y_test.mean())) < 0.005


def test_preprocessor_outputs_clean_numeric_matrix() -> None:
    """Verify ColumnTransformer produces finite output with expected 8 transformed columns."""
    config = load_config()
    X_train, X_val, _, _, _, _ = load_processed_splits(config)

    preprocessor = build_preprocessor(
        numeric_features=list(config["preprocessing"]["numeric_features"]),
        categorical_features=list(config["preprocessing"]["categorical_features"]),
    )
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)

    assert X_train_t.shape == (7000, 8)
    assert X_val_t.shape == (1500, 8)
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_val_t).any()


def test_sensor_feature_engineer_physics_formulas_and_immutability() -> None:
    """Verify SensorFeatureEngineer physics calculations and non-mutation of input DataFrame."""
    sample = pd.DataFrame(
        [
            {
                "Type": "M",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 100,
            }
        ]
    )
    original_cols = list(sample.columns)

    engineer = SensorFeatureEngineer(
        selected_engineered_features=["temp_diff_K", "power_W", "overstrain_Nm_min"]
    )
    transformed = engineer.fit_transform(sample)

    assert list(sample.columns) == original_cols
    assert transformed.loc[0, "temp_diff_K"] == pytest.approx(10.0)
    assert transformed.loc[0, "overstrain_Nm_min"] == pytest.approx(4000.0)
    assert transformed.loc[0, "power_W"] == pytest.approx(40.0 * 1500.0 * (2.0 * math.pi / 60.0))


def test_step6_report_and_correlation_plot_exist() -> None:
    """Verify Step 6 feature engineering JSON report and heatmap plot exist."""
    config = load_config()
    results_dir = resolve_path(config["paths"]["experiment_results_dir"])

    report_path = results_dir / "step6_feature_engineering_report.json"
    heatmap_path = results_dir / "step6_engineered_correlations.png"
    assert report_path.is_file()
    assert heatmap_path.is_file() and heatmap_path.stat().st_size > 0

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(report["selected_engineered_features"]) >= 1
    assert "engineered_feature_docs" in report
