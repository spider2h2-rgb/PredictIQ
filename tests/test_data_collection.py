"""Unit and integration tests for Phase 1 Step 2 (Dataset Collection)."""

import json

from src.data.collect_data import inspect_dataset, load_dataset, validate_dtypes
from src.utils.config import load_config, resolve_path


def test_load_config_contains_dataset_metadata() -> None:
    """Verify configs/config.yaml contains required AI4I 2020 dataset metadata."""
    config = load_config()
    dataset_cfg = config["dataset"]

    assert dataset_cfg["name"] == "AI4I 2020 Predictive Maintenance Dataset"
    assert dataset_cfg["raw_filename"] == "ai4i2020.csv"
    assert dataset_cfg["target_column"] == "Machine failure"
    assert dataset_cfg["id_columns"] == ["UDI", "Product ID"]
    assert dataset_cfg["failure_mode_columns"] == ["TWF", "HDF", "PWF", "OSF", "RNF"]
    assert len(dataset_cfg["feature_columns"]) == 6


def test_raw_dataset_downloaded_and_shape() -> None:
    """Verify the raw CSV exists and loads with expected AI4I 2020 dimensions."""
    config = load_config()
    csv_path = resolve_path(config["paths"]["raw_data_dir"]) / config["dataset"]["raw_filename"]

    assert csv_path.is_file(), f"Raw dataset CSV missing at {csv_path}"
    df = load_dataset(csv_path)
    assert df.shape == (10000, 14)


def test_validate_dtypes_passes_on_ai4i_dataset() -> None:
    """Verify schema and semantic dtype validation passes on the collected dataset."""
    config = load_config()
    csv_path = resolve_path(config["paths"]["raw_data_dir"]) / config["dataset"]["raw_filename"]
    df = load_dataset(csv_path)

    result = validate_dtypes(df)
    assert result["passed"] is True
    assert result["missing_columns"] == []
    assert result["unexpected_columns"] == []


def test_validate_dtypes_flags_mismatched_dtype_and_missing_column() -> None:
    """Verify dtype validation detects type mismatches and dropped columns."""
    config = load_config()
    csv_path = resolve_path(config["paths"]["raw_data_dir"]) / config["dataset"]["raw_filename"]
    df = load_dataset(csv_path).head(20).copy()

    broken_dtype_df = df.copy()
    broken_dtype_df["Torque [Nm]"] = broken_dtype_df["Torque [Nm]"].astype(str)
    dtype_result = validate_dtypes(broken_dtype_df)
    assert dtype_result["passed"] is False
    assert dtype_result["dtype_checks"]["Torque [Nm]"]["valid"] is False

    missing_col_df = df.drop(columns=["Machine failure"])
    missing_result = validate_dtypes(missing_col_df)
    assert missing_result["passed"] is False
    assert "Machine failure" in missing_result["missing_columns"]


def test_inspect_dataset_separates_features_and_targets() -> None:
    """Verify feature, ID, target, and failure-mode columns are strictly separated and summary exists."""
    config = load_config()
    csv_path = resolve_path(config["paths"]["raw_data_dir"]) / config["dataset"]["raw_filename"]
    df = load_dataset(csv_path)

    summary = inspect_dataset(df, config)
    feature_set = set(summary["feature_columns"])
    excluded_set = (
        {summary["target_column"]}
        | set(summary["id_columns"])
        | set(summary["failure_mode_columns"])
    )
    assert feature_set.isdisjoint(excluded_set)
    assert summary["shape"] == {"rows": 10000, "columns": 14}
    assert summary["target_distribution"]["0"]["count"] + summary["target_distribution"]["1"]["count"] == 10000

    summary_path = (
        resolve_path(config["paths"]["experiment_results_dir"])
        / "step2_dataset_summary.json"
    )
    assert summary_path.is_file(), f"Summary JSON missing at {summary_path}"
    saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved_summary["shape"] == {"rows": 10000, "columns": 14}
    assert saved_summary["dtype_validation"]["passed"] is True
