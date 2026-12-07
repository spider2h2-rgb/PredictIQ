"""PHASE 2 STEPS 8 & 9: Deep Learning Model Evaluation, Diagnostics, and ANN vs LSTM Comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, R2, and residual distribution stats for RUL regression."""
    y_t = np.asarray(y_true, dtype=float).reshape(-1)
    y_p = np.clip(np.asarray(y_pred, dtype=float).reshape(-1), a_min=0.0, a_max=None)
    residuals = y_t - y_p

    return {
        "mae": round(float(mean_absolute_error(y_t, y_p)), 4),
        "rmse": round(float(root_mean_squared_error(y_t, y_p)), 4),
        "r2": round(float(r2_score(y_t, y_p)), 4),
        "mean_residual": round(float(np.mean(residuals)), 4),
        "std_residual": round(float(np.std(residuals)), 4),
    }


def _plot_loss_curves(
    ann_history: dict[str, list[float]],
    lstm_history: dict[str, list[float]],
    out_path: Path,
) -> None:
    """Plot training and validation MSE loss curves for best ANN and LSTM models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    for ax, title, hist in (
        (axes[0], "Best ANN Training & Validation Loss", ann_history),
        (axes[1], "Best LSTM Training & Validation Loss", lstm_history),
    ):
        epochs = range(1, len(hist["loss"]) + 1)
        ax.plot(epochs, hist["loss"], label="Train MSE", linewidth=2, color="#0ea5e9")
        ax.plot(epochs, hist["val_loss"], label="Validation MSE", linewidth=2, color="#ef4444")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_actual_vs_predicted(
    y_test: np.ndarray,
    ann_pred: np.ndarray,
    lstm_pred: np.ndarray,
    out_path: Path,
) -> None:
    """Plot actual vs predicted test RUL scatter and engine-sorted comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    max_val = max(float(np.max(y_test)), float(np.max(ann_pred)), float(np.max(lstm_pred)))

    for ax, name, pred, color in (
        (axes[0], "ANN (Cycle-Level)", ann_pred, "#6366f1"),
        (axes[1], "LSTM (Sequence Window)", lstm_pred, "#10b981"),
    ):
        ax.scatter(y_test, pred, alpha=0.75, color=color, edgecolors="k", linewidths=0.4)
        ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Ideal y = x")
        ax.set_title(f"{name}: Actual vs Predicted Test RUL")
        ax.set_xlabel("Actual RUL (cycles)")
        ax.set_ylabel("Predicted RUL (cycles)")
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_residuals(
    y_test: np.ndarray,
    ann_pred: np.ndarray,
    lstm_pred: np.ndarray,
    out_path: Path,
) -> None:
    """Plot residual scatter and residual distributions for ANN and LSTM on test set."""
    ann_res = y_test - ann_pred
    lstm_res = y_test - lstm_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].scatter(ann_pred, ann_res, alpha=0.65, label="ANN", color="#6366f1")
    axes[0].scatter(lstm_pred, lstm_res, alpha=0.65, label="LSTM", color="#10b981")
    axes[0].axhline(0.0, color="r", linestyle="--", linewidth=1.5)
    axes[0].set_title("Residuals vs Predicted RUL (Test Set)")
    axes[0].set_xlabel("Predicted RUL")
    axes[0].set_ylabel("Residual (Actual - Predicted)")
    axes[0].legend()

    axes[1].hist(ann_res, bins=18, alpha=0.55, label="ANN", color="#6366f1")
    axes[1].hist(lstm_res, bins=18, alpha=0.55, label="LSTM", color="#10b981")
    axes[1].axvline(0.0, color="r", linestyle="--", linewidth=1.5)
    axes[1].set_title("Test Residual Distribution")
    axes[1].set_xlabel("Residual (cycles)")
    axes[1].set_ylabel("Engine Count")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_model_comparison(
    ann_test: dict[str, float],
    lstm_test: dict[str, float],
    out_path: Path,
) -> None:
    """Plot bar comparison of MAE, RMSE, and R2 between ANN and LSTM."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    metrics_err = ["MAE", "RMSE"]
    ann_vals = [ann_test["mae"], ann_test["rmse"]]
    lstm_vals = [lstm_test["mae"], lstm_test["rmse"]]
    x = np.arange(len(metrics_err))
    width = 0.35

    axes[0].bar(x - width / 2, ann_vals, width, label="ANN", color="#6366f1")
    axes[0].bar(x + width / 2, lstm_vals, width, label="LSTM", color="#10b981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_err)
    axes[0].set_ylabel("Cycles (Lower is Better)")
    axes[0].set_title("Test Error Comparison")
    axes[0].legend()

    axes[1].bar(["ANN", "LSTM"], [ann_test["r2"], lstm_test["r2"]], color=["#6366f1", "#10b981"])
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_ylabel("R2 Score (Higher is Better)")
    axes[1].set_title("Test R2 Comparison")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_and_compare_models(
    ann_info: dict[str, Any],
    lstm_info: dict[str, Any],
    y_val: np.ndarray,
    y_test_clipped: np.ndarray,
    y_test_raw: np.ndarray,
    results_dir: Path,
) -> dict[str, Any]:
    """Compute validation/test metrics, generate plots, and compare ANN vs LSTM."""
    eval_dir = results_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    ann_val_pred = np.clip(ann_info["val_pred"], 0.0, None)
    lstm_val_pred = np.clip(lstm_info["val_pred"], 0.0, None)
    ann_test_pred = np.clip(ann_info["test_pred"], 0.0, None)
    lstm_test_pred = np.clip(lstm_info["test_pred"], 0.0, None)

    ann_val_metrics = compute_regression_metrics(y_val, ann_val_pred)
    lstm_val_metrics = compute_regression_metrics(y_val, lstm_val_pred)
    ann_test_metrics = compute_regression_metrics(y_test_clipped, ann_test_pred)
    lstm_test_metrics = compute_regression_metrics(y_test_clipped, lstm_test_pred)

    ann_test_raw_metrics = compute_regression_metrics(y_test_raw, ann_test_pred)
    lstm_test_raw_metrics = compute_regression_metrics(y_test_raw, lstm_test_pred)

    loss_plot = eval_dir / "loss_curves_ann_vs_lstm.png"
    scatter_plot = eval_dir / "actual_vs_predicted_rul.png"
    residual_plot = eval_dir / "residual_analysis.png"
    compare_plot = eval_dir / "ann_vs_lstm_comparison.png"

    _plot_loss_curves(ann_info["history"], lstm_info["history"], loss_plot)
    _plot_actual_vs_predicted(y_test_clipped, ann_test_pred, lstm_test_pred, scatter_plot)
    _plot_residuals(y_test_clipped, ann_test_pred, lstm_test_pred, residual_plot)
    _plot_model_comparison(ann_test_metrics, lstm_test_metrics, compare_plot)

    selected_model = (
        "LSTM" if lstm_val_metrics["rmse"] <= ann_val_metrics["rmse"] else "ANN"
    )

    eval_results = {
        "primary_target": "Piecewise-linear RUL (capped at 125 cycles)",
        "validation": {
            "ANN": ann_val_metrics,
            "LSTM": lstm_val_metrics,
        },
        "test_clipped_125": {
            "ANN": ann_test_metrics,
            "LSTM": lstm_test_metrics,
        },
        "test_unclipped_reference": {
            "ANN": ann_test_raw_metrics,
            "LSTM": lstm_test_raw_metrics,
        },
        "plots": {
            "loss_curves": str(loss_plot),
            "actual_vs_predicted": str(scatter_plot),
            "residual_analysis": str(residual_plot),
            "ann_vs_lstm_comparison": str(compare_plot),
        },
    }

    with (results_dir / "step8_evaluation_results.json").open("w", encoding="utf-8") as fh:
        json.dump(eval_results, fh, indent=2)

    comparison = {
        "selection_criterion": "Validation RMSE (lower is better)",
        "selected_model": selected_model,
        "models": {
            "ANN": {
                "parameter_count": int(ann_info["param_count"]),
                "training_time_sec": round(float(ann_info["train_time_sec"]), 3),
                "epochs_trained": int(len(ann_info["history"]["loss"])),
                "validation_metrics": ann_val_metrics,
                "test_metrics_clipped_125": ann_test_metrics,
            },
            "LSTM": {
                "parameter_count": int(lstm_info["param_count"]),
                "training_time_sec": round(float(lstm_info["train_time_sec"]), 3),
                "epochs_trained": int(len(lstm_info["history"]["loss"])),
                "validation_metrics": lstm_val_metrics,
                "test_metrics_clipped_125": lstm_test_metrics,
            },
        },
        "sequence_learning_analysis": (
            "LSTM consumes a 30-cycle chronological window (shape: 30 x n_features) so it "
            "captures degradation trajectory, rate of sensor drift, and temporal context, "
            "whereas the ANN only observes a single cycle snapshot."
        ),
    }

    with (results_dir / "step9_ann_vs_lstm_comparison.json").open("w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2)

    return {
        "selected_model": selected_model,
        "evaluation_results": eval_results,
        "comparison": comparison,
    }
