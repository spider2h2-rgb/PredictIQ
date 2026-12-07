"""Verification tests for Phase 2 Deep Learning (NASA C-MAPSS FD001 RUL)."""

import json

import pandas as pd
import pytest

from src.dl.ann import build_ann_model
from src.dl.collect_cmapss import load_cmapss_fd001
from src.dl.lstm import build_lstm_model
from src.dl.predict_rul import PredictIQRULPredictor
from src.dl.sequence_preprocessing import (
    add_piecewise_rul,
    create_chronological_sequences,
    split_by_engine_id,
)
from src.utils.config import load_config, resolve_path


def test_phase2_env_and_cmapss_data() -> None:
    """Verify TensorFlow env report and NASA C-MAPSS FD001 dataset dimensions."""
    config = load_config()
    p2_cfg = config["phase2"]
    results_dir = resolve_path(p2_cfg["results_dir"])

    env_report = json.loads((results_dir / "step1_dl_env_report.json").read_text(encoding="utf-8"))
    assert env_report["phase1_artifacts_verified"] is True
    assert len(env_report["cpu_devices"]) >= 1

    raw_dir = resolve_path(p2_cfg["raw_dir"])
    train_df, test_df, rul_df = load_cmapss_fd001(raw_dir)
    assert train_df.shape == (20631, 26)
    assert test_df.shape == (13096, 26)
    assert rul_df.shape == (100, 1)
    assert train_df["unit_id"].nunique() == 100
    assert test_df["unit_id"].nunique() == 100


def test_phase2_eda_and_preprocessing_zero_leakage() -> None:
    """Verify engine-ID split has zero overlap, RUL capping works, and EDA plots exist."""
    config = load_config()
    p2_cfg = config["phase2"]
    results_dir = resolve_path(p2_cfg["results_dir"])

    eda_summary = json.loads((results_dir / "step3_timeseries_eda.json").read_text(encoding="utf-8"))
    assert len(eda_summary["constant_or_low_info_sensors"]) > 0
    for plot_name in (
        "engine_lifecycles_distribution.png",
        "sensor_degradation_trends.png",
        "sensor_variance_analysis.png",
        "operating_conditions_overview.png",
    ):
        plot_path = results_dir / "eda" / plot_name
        assert plot_path.is_file() and plot_path.stat().st_size > 0

    raw_dir = resolve_path(p2_cfg["raw_dir"])
    train_df, _, _ = load_cmapss_fd001(raw_dir)
    labeled = add_piecewise_rul(train_df, rul_cap=125)
    assert labeled["RUL"].max() <= 125
    assert labeled["RUL"].min() >= 0

    train_split, val_split, train_ids, val_ids = split_by_engine_id(labeled, val_ratio=0.20, random_state=42)
    assert set(train_ids).isdisjoint(set(val_ids))
    assert len(train_ids) == 80 and len(val_ids) == 20
    assert set(train_split["unit_id"].unique()).isdisjoint(set(val_split["unit_id"].unique()))

    X_seq, X_tab, y = create_chronological_sequences(
        train_split[train_split["unit_id"] == train_ids[0]],
        feature_cols=["sensor_2", "sensor_4", "sensor_11"],
        window_size=30,
    )
    assert X_seq.ndim == 3 and X_seq.shape[1:] == (30, 3)
    assert X_tab.ndim == 2 and X_tab.shape[1] == 3
    assert len(X_seq) == len(X_tab) == len(y)


def test_ann_and_lstm_model_builders() -> None:
    """Verify ANN and LSTM Keras architectures build with expected input/output shapes."""
    ann = build_ann_model(input_dim=14)
    lstm = build_lstm_model(window_size=30, n_features=14)

    assert ann.input_shape == (None, 14)
    assert ann.output_shape == (None, 1)
    assert lstm.input_shape == (None, 30, 14)
    assert lstm.output_shape == (None, 1)


def test_phase2_reports_plots_saved_models_and_inference() -> None:
    """Verify tuning, evaluation, comparison, saved .keras bundles, and RUL predictor."""
    config = load_config()
    p2_cfg = config["phase2"]
    results_dir = resolve_path(p2_cfg["results_dir"])

    for fname in (
        "step4_preprocessing_summary.json",
        "step7_hyperparameter_tuning.json",
        "step8_evaluation_results.json",
        "step9_ann_vs_lstm_comparison.json",
    ):
        assert (results_dir / fname).is_file(), f"Missing Phase 2 report: {fname}"

    for plot_name in (
        "loss_curves_ann_vs_lstm.png",
        "actual_vs_predicted_rul.png",
        "residual_analysis.png",
        "ann_vs_lstm_comparison.png",
    ):
        plot_path = results_dir / "evaluation" / plot_name
        assert plot_path.is_file() and plot_path.stat().st_size > 0

    comparison = json.loads((results_dir / "step9_ann_vs_lstm_comparison.json").read_text(encoding="utf-8"))
    assert comparison["selected_model"] in {"ANN", "LSTM"}

    version = str(p2_cfg["model_version"])
    dl_dir = resolve_path(config["paths"]["models_dir"]) / f"dl_v{version}"
    for fname in (
        "ann_model.keras",
        "lstm_model.keras",
        "model_config.json",
        "evaluation_results.json",
        "model_version.json",
    ):
        assert (dl_dir / fname).is_file(), f"Missing DL saved artifact: {fname}"

    scaler_path = resolve_path(p2_cfg["scalers_dir"]) / "cmapss_fd001_scaler.joblib"
    assert scaler_path.is_file()

    _, test_df, _ = load_cmapss_fd001(resolve_path(p2_cfg["raw_dir"]))
    predictor = PredictIQRULPredictor()
    result = predictor.predict_engine_rul(test_df[test_df["unit_id"] == 1])
    assert result["predicted_rul"] >= 0.0
    assert result["health_status"] in {"CRITICAL", "WARNING", "HEALTHY"}
    assert result["model_version"] == f"dl-{version}"

    # Short sequence must fail cleanly for LSTM; missing columns must fail for any model
    lstm_predictor = PredictIQRULPredictor(model_type="LSTM")
    with pytest.raises(ValueError):
        lstm_predictor.predict_engine_rul(test_df[test_df["unit_id"] == 1].head(5))

    with pytest.raises(ValueError):
        predictor.predict_engine_rul(pd.DataFrame([{"sensor_1": 100.0}]))
