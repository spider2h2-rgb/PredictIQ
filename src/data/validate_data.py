"""STEP 3: Data Validation for the AI4I 2020 Predictive Maintenance Dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.collect_data import load_dataset
from src.utils.config import load_config, resolve_path

VALID_PRODUCT_TYPES = {"L", "M", "H"}
BINARY_COLUMNS = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]


def check_missing_values(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect per-column and total missing value counts and percentages."""
    total_rows = int(len(df))
    per_column: dict[str, dict[str, Any]] = {}
    total_missing = 0

    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        total_missing += missing_count
        pct = round((missing_count / total_rows) * 100.0, 4) if total_rows else 0.0
        per_column[col] = {"count": missing_count, "percentage": pct}

    return {
        "passed": total_missing == 0,
        "total_missing": total_missing,
        "per_column": per_column,
    }


def check_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Check exact duplicates, duplicate IDs, and duplicate sensor vectors."""
    exact_duplicates = int(df.duplicated().sum())
    duplicate_udi = int(df["UDI"].duplicated().sum()) if "UDI" in df.columns else 0
    duplicate_product_id = (
        int(df["Product ID"].duplicated().sum()) if "Product ID" in df.columns else 0
    )

    sensor_cols = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    available_sensors = [col for col in sensor_cols if col in df.columns]
    duplicate_sensor_rows = (
        int(df.duplicated(subset=available_sensors).sum()) if available_sensors else 0
    )

    return {
        "passed": exact_duplicates == 0 and duplicate_udi == 0 and duplicate_product_id == 0,
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_udi": duplicate_udi,
        "duplicate_product_id": duplicate_product_id,
        "duplicate_sensor_vectors": duplicate_sensor_rows,
    }


def check_invalid_values(df: pd.DataFrame) -> dict[str, Any]:
    """Validate physical sensor bounds, categorical domain, and binary flags."""
    violations: dict[str, int] = {}

    if "Type" in df.columns:
        violations["invalid_type_values"] = int((~df["Type"].isin(VALID_PRODUCT_TYPES)).sum())
    if "Air temperature [K]" in df.columns:
        air_t = df["Air temperature [K]"]
        violations["air_temp_out_of_range"] = int(((air_t <= 250.0) | (air_t >= 350.0)).sum())
    if "Process temperature [K]" in df.columns:
        proc_t = df["Process temperature [K]"]
        violations["process_temp_out_of_range"] = int(((proc_t <= 250.0) | (proc_t >= 360.0)).sum())
    if "Rotational speed [rpm]" in df.columns:
        violations["non_positive_rotational_speed"] = int((df["Rotational speed [rpm]"] <= 0).sum())
    if "Torque [Nm]" in df.columns:
        violations["negative_torque"] = int((df["Torque [Nm]"] < 0).sum())
    if "Tool wear [min]" in df.columns:
        violations["negative_tool_wear"] = int((df["Tool wear [min]"] < 0).sum())

    for col in BINARY_COLUMNS:
        if col in df.columns:
            violations[f"non_binary_{col}"] = int((~df[col].isin([0, 1])).sum())

    total_violations = sum(violations.values())
    return {
        "passed": total_violations == 0,
        "total_violations": total_violations,
        "violations": violations,
    }


def check_data_consistency(df: pd.DataFrame) -> dict[str, Any]:
    """Verify domain relationships and record AI4I target/failure-mode consistency details."""
    process_below_air = int((df["Process temperature [K]"] < df["Air temperature [K]"]).sum())

    product_prefix = df["Product ID"].astype(str).str[0]
    type_prefix_mismatch = int((product_prefix != df["Type"].astype(str)).sum())

    mode_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    mode_sum = df[mode_cols].sum(axis=1)
    any_mode = (mode_sum > 0).astype(int)

    machine_failure_1_no_mode = int(((df["Machine failure"] == 1) & (any_mode == 0)).sum())
    any_mode_1_machine_failure_0 = int(((df["Machine failure"] == 0) & (any_mode == 1)).sum())
    rnf_1_machine_failure_0 = int(((df["Machine failure"] == 0) & (df["RNF"] == 1)).sum())
    multi_mode_failures = int((mode_sum > 1).sum())

    hard_passed = process_below_air == 0 and type_prefix_mismatch == 0
    return {
        "passed": hard_passed,
        "hard_checks": {
            "process_temp_below_air_temp": process_below_air,
            "product_id_type_prefix_mismatch": type_prefix_mismatch,
        },
        "target_mode_observations": {
            "machine_failure_1_no_mode": machine_failure_1_no_mode,
            "any_mode_1_machine_failure_0": any_mode_1_machine_failure_0,
            "rnf_1_machine_failure_0": rnf_1_machine_failure_0,
            "multi_mode_failures": multi_mode_failures,
            "note": (
                "In AI4I 2020, RNF (Random Failure) can occur independently of the Machine failure "
                "flag, and a small number of Machine failure=1 rows have no specific sub-mode flag."
            ),
        },
    }


def run_data_validation(config_path: Path | None = None) -> dict[str, Any]:
    """Execute all Step 3 validation checks and save the validation report JSON."""
    config = load_config(config_path)
    raw_csv_path = (
        resolve_path(config["paths"]["raw_data_dir"]) / config["dataset"]["raw_filename"]
    )
    df = load_dataset(raw_csv_path)

    missing_report = check_missing_values(df)
    duplicate_report = check_duplicates(df)
    invalid_report = check_invalid_values(df)
    consistency_report = check_data_consistency(df)

    overall_passed = (
        missing_report["passed"]
        and duplicate_report["passed"]
        and invalid_report["passed"]
        and consistency_report["passed"]
    )

    report = {
        "dataset": config["dataset"]["name"],
        "rows_validated": int(len(df)),
        "columns_validated": int(df.shape[1]),
        "overall_passed": overall_passed,
        "missing_values": missing_report,
        "duplicates": duplicate_report,
        "invalid_values": invalid_report,
        "data_consistency": consistency_report,
    }

    results_dir = resolve_path(config["paths"]["experiment_results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "step3_validation_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"Data Validation Passed: {overall_passed}")
    print(f"Total Missing Values: {missing_report['total_missing']}")
    print(
        "Duplicates (exact / UDI / Product ID): "
        f"{duplicate_report['exact_duplicate_rows']} / "
        f"{duplicate_report['duplicate_udi']} / "
        f"{duplicate_report['duplicate_product_id']}"
    )
    print(f"Invalid Value Violations: {invalid_report['total_violations']}")
    print(f"Consistency Observations: {consistency_report['target_mode_observations']}")
    print(f"Validation Report Saved To: {report_path}")

    if not overall_passed:
        raise ValueError("Data validation failed hard checks. Inspect step3_validation_report.json.")
    return report


if __name__ == "__main__":
    run_data_validation()
