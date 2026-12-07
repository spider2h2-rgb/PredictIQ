"""Tests for Phase 1 Steps 3 (Data Validation) and 4 (Exploratory Data Analysis)."""

import json

from src.data.collect_data import load_dataset
from src.data.validate_data import (
    check_data_consistency,
    check_duplicates,
    check_invalid_values,
    check_missing_values,
)
from src.utils.config import load_config, resolve_path


def test_validation_checks_pass_on_raw_data() -> None:
    """Verify Step 3 checks pass on ai4i2020.csv with zero missing/duplicate/invalid values."""
    config = load_config()
    csv_path = resolve_path(config["paths"]["raw_data_dir"]) / config["dataset"]["raw_filename"]
    df = load_dataset(csv_path)

    assert check_missing_values(df)["passed"] is True
    assert check_duplicates(df)["passed"] is True
    assert check_invalid_values(df)["passed"] is True
    assert check_data_consistency(df)["passed"] is True


def test_validation_catches_synthetic_defects() -> None:
    """Verify Step 3 helpers catch missing values, duplicates, negative torque, and consistency errors."""
    config = load_config()
    csv_path = resolve_path(config["paths"]["raw_data_dir"]) / config["dataset"]["raw_filename"]
    sample = load_dataset(csv_path).head(10).copy()

    missing_df = sample.copy()
    missing_df.loc[0, "Torque [Nm]"] = None
    assert check_missing_values(missing_df)["passed"] is False

    dup_df = sample.iloc[[0, 0, 1]].copy()
    assert check_duplicates(dup_df)["passed"] is False

    invalid_df = sample.copy()
    invalid_df.loc[0, "Torque [Nm]"] = -5.0
    assert check_invalid_values(invalid_df)["passed"] is False

    inconsistent_df = sample.copy()
    inconsistent_df.loc[0, "Process temperature [K]"] = 290.0
    inconsistent_df.loc[0, "Air temperature [K]"] = 300.0
    assert check_data_consistency(inconsistent_df)["passed"] is False


def test_step3_and_step4_artifacts_exist() -> None:
    """Verify validation report, EDA JSON summary, and all 5 EDA plots exist and are non-empty."""
    config = load_config()
    results_dir = resolve_path(config["paths"]["experiment_results_dir"])

    val_report = json.loads((results_dir / "step3_validation_report.json").read_text(encoding="utf-8"))
    assert val_report["overall_passed"] is True
    assert val_report["rows_validated"] == 10000

    eda_summary = json.loads((results_dir / "step4_eda_summary.json").read_text(encoding="utf-8"))
    assert "univariate_numeric" in eda_summary
    assert "iqr_outliers" in eda_summary

    expected_plots = [
        "failure_distribution.png",
        "sensor_distributions.png",
        "sensor_boxplots_by_failure.png",
        "correlation_heatmap.png",
        "feature_relationships.png",
    ]
    eda_dir = results_dir / "eda"
    for plot_name in expected_plots:
        plot_path = eda_dir / plot_name
        assert plot_path.is_file(), f"Missing EDA plot: {plot_path}"
        assert plot_path.stat().st_size > 0, f"Empty EDA plot: {plot_path}"
