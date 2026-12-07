"""STEP 2: Dataset Collection for the AI4I 2020 Predictive Maintenance Dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.utils.config import load_config, resolve_path

FEATURE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "UDI": {
        "role": "identifier",
        "description": "Unique record identifier (1 to 10000); excluded from modeling.",
    },
    "Product ID": {
        "role": "identifier",
        "description": "Product serial ID prefixed with quality variant (L, M, or H); excluded from modeling.",
    },
    "Type": {
        "role": "input_feature",
        "description": "Product quality variant categorical feature (L = Low, M = Medium, H = High).",
    },
    "Air temperature [K]": {
        "role": "input_feature",
        "description": "Ambient air temperature around the machine in Kelvin.",
    },
    "Process temperature [K]": {
        "role": "input_feature",
        "description": "Internal machining process temperature in Kelvin.",
    },
    "Rotational speed [rpm]": {
        "role": "input_feature",
        "description": "Spindle rotational speed in revolutions per minute.",
    },
    "Torque [Nm]": {
        "role": "input_feature",
        "description": "Applied mechanical torque in Newton-meters.",
    },
    "Tool wear [min]": {
        "role": "input_feature",
        "description": "Cumulative tool wear duration in minutes.",
    },
    "Machine failure": {
        "role": "target",
        "description": "Primary binary target indicating whether the machine failed (1) or operated normally (0).",
    },
    "TWF": {
        "role": "failure_mode_subtarget",
        "description": "Tool Wear Failure binary flag; post-outcome failure mode excluded from input features to prevent leakage.",
    },
    "HDF": {
        "role": "failure_mode_subtarget",
        "description": "Heat Dissipation Failure binary flag; post-outcome failure mode excluded from input features to prevent leakage.",
    },
    "PWF": {
        "role": "failure_mode_subtarget",
        "description": "Power Failure binary flag; post-outcome failure mode excluded from input features to prevent leakage.",
    },
    "OSF": {
        "role": "failure_mode_subtarget",
        "description": "Overstrain Failure binary flag; post-outcome failure mode excluded from input features to prevent leakage.",
    },
    "RNF": {
        "role": "failure_mode_subtarget",
        "description": "Random Failure binary flag; post-outcome failure mode excluded from input features to prevent leakage.",
    },
}

EXPECTED_DTYPES: dict[str, str] = {
    "UDI": "integer",
    "Product ID": "string",
    "Type": "string",
    "Air temperature [K]": "float",
    "Process temperature [K]": "float",
    "Rotational speed [rpm]": "integer",
    "Torque [Nm]": "float",
    "Tool wear [min]": "integer",
    "Machine failure": "binary_int",
    "TWF": "binary_int",
    "HDF": "binary_int",
    "PWF": "binary_int",
    "OSF": "binary_int",
    "RNF": "binary_int",
}


def _matches_expected_kind(series: pd.Series, expected_kind: str) -> bool:
    """Check whether a Pandas Series conforms to a semantic dtype category."""
    if expected_kind == "integer":
        return bool(pd.api.types.is_integer_dtype(series))
    if expected_kind == "float":
        return bool(pd.api.types.is_float_dtype(series))
    if expected_kind == "string":
        return bool(pd.api.types.is_string_dtype(series))
    if expected_kind == "binary_int":
        if not pd.api.types.is_integer_dtype(series):
            return False
        unique_values = set(series.dropna().unique().tolist())
        return unique_values.issubset({0, 1})
    raise ValueError(f"Unsupported expected dtype kind: {expected_kind}")


def download_dataset(
    url: str,
    destination: Path,
    force: bool = False,
    timeout: int = 30,
) -> Path:
    """Download the dataset CSV atomically if not already cached locally."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not force and destination.is_file() and destination.stat().st_size > 0:
        return destination

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    if not response.content:
        raise ValueError(f"Downloaded empty response from {url}")

    tmp_path = destination.with_suffix(f"{destination.suffix}.tmp")
    tmp_path.write_bytes(response.content)
    tmp_path.replace(destination)
    return destination


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the dataset CSV into a Pandas DataFrame."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")
    return pd.read_csv(csv_path)


def validate_dtypes(df: pd.DataFrame) -> dict[str, Any]:
    """Validate expected columns and semantic data types on the loaded DataFrame."""
    expected_columns = list(EXPECTED_DTYPES.keys())
    actual_columns = list(df.columns)

    missing_columns = [col for col in expected_columns if col not in df.columns]
    unexpected_columns = [col for col in actual_columns if col not in EXPECTED_DTYPES]

    dtype_checks: dict[str, dict[str, Any]] = {}
    all_valid = not missing_columns and not unexpected_columns

    for col, expected_kind in EXPECTED_DTYPES.items():
        if col not in df.columns:
            dtype_checks[col] = {
                "actual_dtype": None,
                "expected_kind": expected_kind,
                "valid": False,
            }
            all_valid = False
            continue

        valid = _matches_expected_kind(df[col], expected_kind)
        dtype_checks[col] = {
            "actual_dtype": str(df[col].dtype),
            "expected_kind": expected_kind,
            "valid": valid,
        }
        if not valid:
            all_valid = False

    return {
        "passed": all_valid,
        "missing_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "dtype_checks": dtype_checks,
    }


def inspect_dataset(df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Build a structured inspection summary of shape, schema, targets, and sample rows."""
    dataset_cfg = config["dataset"]
    target_col = dataset_cfg["target_column"]
    failure_mode_cols = list(dataset_cfg["failure_mode_columns"])
    id_cols = list(dataset_cfg["id_columns"])
    feature_cols = list(dataset_cfg["feature_columns"])

    dtype_validation = validate_dtypes(df)
    target_counts = df[target_col].value_counts().sort_index()
    total_rows = int(len(df))

    target_distribution = {
        str(int(label)): {
            "count": int(count),
            "percentage": round((int(count) / total_rows) * 100.0, 4) if total_rows else 0.0,
        }
        for label, count in target_counts.items()
    }
    failure_mode_counts = {col: int(df[col].sum()) for col in failure_mode_cols}

    return {
        "dataset_name": dataset_cfg["name"],
        "shape": {"rows": total_rows, "columns": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "id_columns": id_cols,
        "feature_columns": feature_cols,
        "target_column": target_col,
        "failure_mode_columns": failure_mode_cols,
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "target_distribution": target_distribution,
        "failure_mode_counts": failure_mode_counts,
        "dtype_validation": dtype_validation,
        "sample_rows": df.head(5).to_dict(orient="records"),
    }


def _print_summary(summary: dict[str, Any], csv_path: Path, summary_path: Path) -> None:
    """Print a concise dataset inspection summary to stdout."""
    shape = summary["shape"]
    print(f"Dataset: {summary['dataset_name']}")
    print(f"CSV Path: {csv_path}")
    print(f"Shape: {shape['rows']} rows x {shape['columns']} columns")
    print(f"Primary Target: {summary['target_column']}")
    print(f"Target Distribution: {summary['target_distribution']}")
    print(f"Failure Mode Counts: {summary['failure_mode_counts']}")
    print(f"Dtype Validation Passed: {summary['dtype_validation']['passed']}")
    print(f"Summary Saved To: {summary_path}")


def run_data_collection(
    config_path: Path | None = None,
    force_download: bool = False,
) -> dict[str, Any]:
    """Download, load, inspect, and dtype-validate the AI4I 2020 dataset."""
    config = load_config(config_path)
    dataset_cfg = config["dataset"]
    paths_cfg = config["paths"]

    raw_csv_path = resolve_path(paths_cfg["raw_data_dir"]) / dataset_cfg["raw_filename"]
    download_dataset(
        url=dataset_cfg["source_url"],
        destination=raw_csv_path,
        force=force_download,
    )

    df = load_dataset(raw_csv_path)
    summary = inspect_dataset(df, config)
    if not summary["dtype_validation"]["passed"]:
        raise ValueError(
            f"Dataset dtype validation failed: {summary['dtype_validation']}"
        )

    results_dir = resolve_path(paths_cfg["experiment_results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "step2_dataset_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    _print_summary(summary, raw_csv_path, summary_path)
    return summary


def main() -> None:
    """CLI entrypoint for Step 2 dataset collection."""
    parser = argparse.ArgumentParser(description="Download and inspect AI4I 2020 dataset.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download the dataset even if the local CSV already exists.",
    )
    args = parser.parse_args()
    run_data_collection(force_download=args.force)


if __name__ == "__main__":
    main()
