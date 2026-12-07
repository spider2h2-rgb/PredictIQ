"""PHASE 2 STEP 4: Leak-Free Time-Series Preprocessing and Sequence Windowing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src.dl.collect_cmapss import load_cmapss_fd001
from src.utils.config import load_config, resolve_path


def add_piecewise_rul(train_df: pd.DataFrame, rul_cap: int = 125) -> pd.DataFrame:
    """Compute per-cycle RUL from run-to-failure end cycle and apply piecewise linear cap."""
    out = train_df.copy()
    max_cycle = out.groupby("unit_id")["cycle"].transform("max")
    raw_rul = max_cycle - out["cycle"]
    out["RUL"] = raw_rul.clip(upper=rul_cap)
    return out


def split_by_engine_id(
    train_df: pd.DataFrame,
    val_ratio: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, list[int], list[int]]:
    """Split training engines into disjoint train and validation engine IDs."""
    unit_ids = sorted(train_df["unit_id"].unique().tolist())
    train_ids, val_ids = train_test_split(
        unit_ids,
        test_size=val_ratio,
        random_state=random_state,
        shuffle=True,
    )
    train_ids = sorted(int(u) for u in train_ids)
    val_ids = sorted(int(u) for u in val_ids)

    train_split = train_df[train_df["unit_id"].isin(train_ids)].copy()
    val_split = train_df[train_df["unit_id"].isin(val_ids)].copy()
    return train_split, val_split, train_ids, val_ids


def select_informative_sensors(
    train_split_df: pd.DataFrame,
    std_threshold: float = 1e-3,
) -> tuple[list[str], list[str]]:
    """Select non-constant sensor/setting features strictly from the training engines."""
    candidate_cols = [
        c for c in train_split_df.columns if c.startswith("sensor_") or c.startswith("op_setting_")
    ]
    selected: list[str] = []
    dropped: list[str] = []

    for col in candidate_cols:
        std_val = float(train_split_df[col].std())
        n_unique = int(train_split_df[col].nunique())
        if std_val < std_threshold or n_unique <= 2:
            dropped.append(col)
        else:
            selected.append(col)
    return selected, dropped


def fit_and_save_scaler(
    train_split_df: pd.DataFrame,
    feature_cols: list[str],
    scaler_path: Path,
    window_size: int,
    rul_cap: int,
) -> MinMaxScaler:
    """Fit MinMaxScaler strictly on training engine rows and persist scaler + metadata."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_split_df[feature_cols].to_numpy(dtype=np.float32))

    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)

    meta_path = scaler_path.with_name(f"{scaler_path.stem}_meta.json")
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "scaler_type": "MinMaxScaler(feature_range=(0, 1))",
                "feature_columns": feature_cols,
                "n_features": len(feature_cols),
                "window_size": window_size,
                "rul_cap": rul_cap,
            },
            fh,
            indent=2,
        )
    return scaler


def scale_dataframe(
    df: pd.DataFrame,
    feature_cols: list[str],
    scaler: MinMaxScaler,
) -> pd.DataFrame:
    """Apply a fitted scaler to selected feature columns on a DataFrame copy."""
    out = df.copy()
    out[feature_cols] = scaler.transform(out[feature_cols].to_numpy(dtype=np.float32))
    return out


def create_chronological_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int = 30,
    target_col: str = "RUL",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build chronological sliding windows (LSTM) and aligned final-step vectors (ANN)."""
    sequences: list[np.ndarray] = []
    tabular_last: list[np.ndarray] = []
    targets: list[float] = []

    for _, engine_df in df.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=True):
        values = engine_df[feature_cols].to_numpy(dtype=np.float32)
        labels = engine_df[target_col].to_numpy(dtype=np.float32)
        if len(engine_df) < window_size:
            continue

        for end_idx in range(window_size, len(engine_df) + 1):
            sequences.append(values[end_idx - window_size : end_idx])
            tabular_last.append(values[end_idx - 1])
            targets.append(float(labels[end_idx - 1]))

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(tabular_last, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
    )


def prepare_test_last_windows(
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int = 30,
    rul_cap: int = 125,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract each test engine's final window (for LSTM) and final cycle (for ANN)."""
    unit_ids = sorted(test_df["unit_id"].unique().tolist())
    if len(unit_ids) != len(rul_df):
        raise ValueError(
            f"Mismatch between test engines ({len(unit_ids)}) and RUL rows ({len(rul_df)})."
        )

    sequences: list[np.ndarray] = []
    tabular_last: list[np.ndarray] = []

    for uid in unit_ids:
        engine_df = test_df[test_df["unit_id"] == uid].sort_values("cycle")
        values = engine_df[feature_cols].to_numpy(dtype=np.float32)
        if len(values) < window_size:
            pad_rows = np.repeat(values[:1], window_size - len(values), axis=0)
            window = np.vstack([pad_rows, values])
        else:
            window = values[-window_size:]
        sequences.append(window)
        tabular_last.append(values[-1])

    y_raw = rul_df["RUL"].to_numpy(dtype=np.float32)
    y_clipped = np.clip(y_raw, a_min=0.0, a_max=float(rul_cap)).astype(np.float32)

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(tabular_last, dtype=np.float32),
        y_clipped,
        y_raw,
    )


def prepare_cmapss_datasets(config_path: Path | None = None) -> dict[str, Any]:
    """Run Step 4 end-to-end preprocessing and return arrays, scaler, and metadata."""
    config = load_config(config_path)
    p2_cfg = config["phase2"]
    random_state = int(config["project"]["random_state"])
    val_ratio = float(p2_cfg["val_engine_ratio"])
    rul_cap = int(p2_cfg["rul_cap"])
    window_size = int(p2_cfg["window_size"])

    raw_dir = resolve_path(p2_cfg["raw_dir"])
    train_raw, test_raw, rul_raw = load_cmapss_fd001(raw_dir)

    train_labeled = add_piecewise_rul(train_raw, rul_cap=rul_cap)
    train_split_df, val_split_df, train_ids, val_ids = split_by_engine_id(
        train_labeled, val_ratio=val_ratio, random_state=random_state
    )

    selected_features, dropped_features = select_informative_sensors(train_split_df)

    scaler_path = resolve_path(p2_cfg["scalers_dir"]) / "cmapss_fd001_scaler.joblib"
    scaler = fit_and_save_scaler(
        train_split_df,
        selected_features,
        scaler_path=scaler_path,
        window_size=window_size,
        rul_cap=rul_cap,
    )

    train_scaled = scale_dataframe(train_split_df, selected_features, scaler)
    val_scaled = scale_dataframe(val_split_df, selected_features, scaler)
    test_scaled = scale_dataframe(test_raw, selected_features, scaler)

    X_train_seq, X_train_tab, y_train = create_chronological_sequences(
        train_scaled, selected_features, window_size=window_size
    )
    X_val_seq, X_val_tab, y_val = create_chronological_sequences(
        val_scaled, selected_features, window_size=window_size
    )
    X_test_seq, X_test_tab, y_test_clipped, y_test_raw = prepare_test_last_windows(
        test_scaled, rul_raw, selected_features, window_size=window_size, rul_cap=rul_cap
    )

    processed_dir = resolve_path(p2_cfg["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    split_meta = {
        "train_engine_ids": train_ids,
        "val_engine_ids": val_ids,
        "selected_features": selected_features,
        "dropped_constant_features": dropped_features,
        "rul_cap": rul_cap,
        "window_size": window_size,
    }
    with (processed_dir / "split_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(split_meta, fh, indent=2)

    summary = {
        "rul_cap": rul_cap,
        "window_size": window_size,
        "n_selected_features": len(selected_features),
        "selected_features": selected_features,
        "dropped_constant_features": dropped_features,
        "train_engines": len(train_ids),
        "val_engines": len(val_ids),
        "test_engines": int(test_raw["unit_id"].nunique()),
        "shapes": {
            "X_train_seq": list(X_train_seq.shape),
            "X_train_tab": list(X_train_tab.shape),
            "y_train": list(y_train.shape),
            "X_val_seq": list(X_val_seq.shape),
            "X_val_tab": list(X_val_tab.shape),
            "y_val": list(y_val.shape),
            "X_test_seq": list(X_test_seq.shape),
            "X_test_tab": list(X_test_tab.shape),
            "y_test": list(y_test_clipped.shape),
        },
        "scaler_path": str(scaler_path),
        "leakage_prevention": (
            "Split strictly by engine unit_id (80/20); selected informative sensors and fitted "
            "MinMaxScaler exclusively on training engines."
        ),
    }

    results_dir = resolve_path(p2_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "step4_preprocessing_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return {
        "X_train_seq": X_train_seq,
        "X_train_tab": X_train_tab,
        "y_train": y_train,
        "X_val_seq": X_val_seq,
        "X_val_tab": X_val_tab,
        "y_val": y_val,
        "X_test_seq": X_test_seq,
        "X_test_tab": X_test_tab,
        "y_test_clipped": y_test_clipped,
        "y_test_raw": y_test_raw,
        "selected_features": selected_features,
        "scaler_path": scaler_path,
        "summary": summary,
    }


if __name__ == "__main__":
    data = prepare_cmapss_datasets()
    print(json.dumps(data["summary"], indent=2))
