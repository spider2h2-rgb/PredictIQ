"""STEP 5: Leak-free Data Preprocessing and Stratified Splitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.collect_data import load_dataset
from src.utils.config import load_config, resolve_path

VALID_PRODUCT_TYPES = [["L", "M", "H"]]


def separate_features_target(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate valid input features and binary target, excluding IDs and failure sub-modes."""
    feature_cols = list(config["dataset"]["feature_columns"])
    target_col = config["dataset"]["target_column"]

    X = df[feature_cols].copy()
    y = df[target_col].astype(int).copy()
    return X, y


def create_stratified_splits(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create reproducible stratified 70/15/15 train, validation, and test splits."""
    prep_cfg = config["preprocessing"]
    random_state = int(config["project"]["random_state"])
    train_size = float(prep_cfg["train_size"])
    val_size = float(prep_cfg["val_size"])
    test_size = float(prep_cfg["test_size"])

    if abs((train_size + val_size + test_size) - 1.0) > 1e-6:
        raise ValueError("train_size + val_size + test_size must equal 1.0")

    stratify_y = y if prep_cfg.get("stratify", True) else None
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        train_size=train_size,
        random_state=random_state,
        stratify=stratify_y,
    )

    val_ratio_within_temp = val_size / (val_size + test_size)
    stratify_temp = y_temp if prep_cfg.get("stratify", True) else None
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        train_size=val_ratio_within_temp,
        random_state=random_state,
        stratify=stratify_temp,
    )

    return (
        X_train.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_val.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Build a leak-free Scikit-learn ColumnTransformer for numeric and categorical sensors."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=VALID_PRODUCT_TYPES,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def load_processed_splits(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load saved train, validation, and test CSV splits from data/processed/."""
    processed_dir = resolve_path(config["paths"]["processed_data_dir"])
    feature_cols = list(config["dataset"]["feature_columns"])
    target_col = config["dataset"]["target_column"]

    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    return (
        train_df[feature_cols].copy(),
        val_df[feature_cols].copy(),
        test_df[feature_cols].copy(),
        train_df[target_col].astype(int).copy(),
        val_df[target_col].astype(int).copy(),
        test_df[target_col].astype(int).copy(),
    )


def _split_stats(y_split: pd.Series) -> dict[str, Any]:
    """Compute row count and positive failure rate for a split."""
    total = int(len(y_split))
    positives = int(y_split.sum())
    return {
        "rows": total,
        "failure_count": positives,
        "failure_rate_pct": round((positives / total) * 100.0, 4) if total else 0.0,
    }


def run_preprocessing(config_path: Path | None = None) -> dict[str, Any]:
    """Create stratified splits, save processed CSVs, and verify leak-free ColumnTransformer."""
    config = load_config(config_path)
    raw_csv_path = (
        resolve_path(config["paths"]["raw_data_dir"]) / config["dataset"]["raw_filename"]
    )
    df = load_dataset(raw_csv_path)

    X, y = separate_features_target(df, config)
    X_train, X_val, X_test, y_train, y_val, y_test = create_stratified_splits(X, y, config)

    processed_dir = resolve_path(config["paths"]["processed_data_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    target_col = config["dataset"]["target_column"]

    for name, X_split, y_split in (
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ):
        split_df = X_split.copy()
        split_df[target_col] = y_split.values
        split_df.to_csv(processed_dir / f"{name}.csv", index=False)

    numeric_cols = list(config["preprocessing"]["numeric_features"])
    categorical_cols = list(config["preprocessing"]["categorical_features"])
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    # Fit strictly on X_train to prevent any validation/test statistics leakage.
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)
    transformed_names = [str(col) for col in preprocessor.get_feature_names_out()]

    summary = {
        "input_features": list(X.columns),
        "excluded_columns": (
            list(config["dataset"]["id_columns"])
            + list(config["dataset"]["failure_mode_columns"])
            + [target_col]
        ),
        "splits": {
            "train": _split_stats(y_train),
            "val": _split_stats(y_val),
            "test": _split_stats(y_test),
        },
        "transformed_feature_names": transformed_names,
        "transformed_shapes": {
            "train": list(X_train_t.shape),
            "val": list(X_val_t.shape),
            "test": list(X_test_t.shape),
        },
        "leakage_prevention": (
            "Excluded UDI, Product ID, and failure sub-modes (TWF, HDF, PWF, OSF, RNF); "
            "fitted SimpleImputer, StandardScaler, and OneHotEncoder exclusively on X_train."
        ),
    }

    results_dir = resolve_path(config["paths"]["experiment_results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "step5_preprocessing_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Processed CSV splits saved in: {processed_dir}")
    print(f"Split stats: {summary['splits']}")
    print(f"Transformed features ({len(transformed_names)}): {transformed_names}")
    print(f"Preprocessing Summary Saved To: {summary_path}")
    return summary


if __name__ == "__main__":
    run_preprocessing()
