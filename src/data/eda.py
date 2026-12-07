"""STEP 4: Exploratory Data Analysis for the AI4I 2020 Predictive Maintenance Dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data.collect_data import load_dataset
from src.utils.config import load_config, resolve_path


def compute_univariate_stats(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, dict[str, float]]:
    """Calculate descriptive statistics and skewness for each numeric sensor."""
    stats: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        series = df[col]
        desc = series.describe()
        stats[col] = {
            "count": int(desc["count"]),
            "mean": round(float(desc["mean"]), 4),
            "std": round(float(desc["std"]), 4),
            "min": round(float(desc["min"]), 4),
            "q25": round(float(desc["25%"]), 4),
            "median": round(float(desc["50%"]), 4),
            "q75": round(float(desc["75%"]), 4),
            "max": round(float(desc["max"]), 4),
            "skew": round(float(series.skew()), 4),
        }
    return stats


def detect_iqr_outliers(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, dict[str, Any]]:
    """Count lower/upper IQR outliers per numeric sensor without removing physical extremes."""
    outliers: dict[str, dict[str, Any]] = {}
    total_rows = int(len(df))

    for col in numeric_cols:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        count = int(mask.sum())
        failure_rate_in_outliers = (
            round(float(df.loc[mask, "Machine failure"].mean()) * 100.0, 2) if count > 0 else 0.0
        )
        outliers[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_fence": round(lower, 4),
            "upper_fence": round(upper, 4),
            "outlier_count": count,
            "outlier_percentage": round((count / total_rows) * 100.0, 2) if total_rows else 0.0,
            "failure_rate_pct_within_outliers": failure_rate_in_outliers,
        }
    return outliers


def _save_failure_distribution_plot(df: pd.DataFrame, mode_cols: list[str], out_path: Path) -> None:
    """Plot overall target imbalance and failure-mode counts."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    target_counts = df["Machine failure"].value_counts().sort_index()
    sns.barplot(
        x=["Normal (0)", "Failure (1)"],
        y=[int(target_counts.get(0, 0)), int(target_counts.get(1, 0))],
        hue=["Normal (0)", "Failure (1)"],
        palette=["#10b981", "#ef4444"],
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Machine Failure Class Distribution")
    axes[0].set_ylabel("Record Count")
    for idx, val in enumerate([int(target_counts.get(0, 0)), int(target_counts.get(1, 0))]):
        axes[0].text(idx, val + 120, f"{val} ({val / len(df) * 100:.2f}%)", ha="center", fontsize=9)

    mode_counts = df[mode_cols].sum().sort_values(ascending=False)
    sns.barplot(
        x=mode_counts.index.tolist(),
        y=mode_counts.values.tolist(),
        hue=mode_counts.index.tolist(),
        palette="viridis",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Failure Mode Breakdown")
    axes[1].set_ylabel("Positive Flag Count")
    for idx, val in enumerate(mode_counts.values):
        axes[1].text(idx, int(val) + 2, str(int(val)), ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_sensor_distributions_plot(df: pd.DataFrame, numeric_cols: list[str], out_path: Path) -> None:
    """Plot histogram + KDE distributions for all 5 numeric sensor readings."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes_flat = axes.flatten()

    for idx, col in enumerate(numeric_cols):
        sns.histplot(df[col], kde=True, bins=30, color="#0ea5e9", ax=axes_flat[idx])
        axes_flat[idx].set_title(col)
        axes_flat[idx].set_xlabel(col)

    type_counts = df["Type"].value_counts().reindex(["L", "M", "H"])
    sns.barplot(
        x=type_counts.index.tolist(),
        y=type_counts.values.tolist(),
        hue=type_counts.index.tolist(),
        palette="Blues_d",
        legend=False,
        ax=axes_flat[5],
    )
    axes_flat[5].set_title("Product Quality Variant (Type)")
    axes_flat[5].set_ylabel("Count")

    fig.suptitle("Univariate Distributions of Sensors and Product Type", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_boxplots_by_failure(df: pd.DataFrame, numeric_cols: list[str], out_path: Path) -> None:
    """Plot sensor boxplots grouped by Machine failure (0 vs 1)."""
    fig, axes = plt.subplots(1, len(numeric_cols), figsize=(18, 4.8))
    for idx, col in enumerate(numeric_cols):
        sns.boxplot(
            data=df,
            x="Machine failure",
            y=col,
            hue="Machine failure",
            palette=["#10b981", "#ef4444"],
            legend=False,
            ax=axes[idx],
        )
        axes[idx].set_title(col, fontsize=10)
        axes[idx].set_xlabel("Failure (0/1)")

    fig.suptitle("Sensor Distributions & Outliers by Machine Failure", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_correlation_heatmap(df: pd.DataFrame, cols: list[str], out_path: Path) -> pd.DataFrame:
    """Compute and plot Pearson correlation heatmap for numeric sensors and target."""
    corr = df[cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Sensor & Target Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return corr


def _save_feature_relationships_plot(df: pd.DataFrame, out_path: Path) -> None:
    """Plot key bivariate physical relationships colored by Machine failure."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    sns.scatterplot(
        data=df,
        x="Rotational speed [rpm]",
        y="Torque [Nm]",
        hue="Machine failure",
        palette={0: "#64748b", 1: "#ef4444"},
        alpha=0.55,
        s=20,
        ax=axes[0],
    )
    axes[0].set_title("Torque vs Rotational Speed")

    sns.scatterplot(
        data=df,
        x="Air temperature [K]",
        y="Process temperature [K]",
        hue="Machine failure",
        palette={0: "#64748b", 1: "#ef4444"},
        alpha=0.55,
        s=20,
        ax=axes[1],
    )
    axes[1].set_title("Process Temperature vs Air Temperature")

    fig.suptitle("Key Physical Sensor Relationships by Failure State", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_eda(config_path: Path | None = None) -> dict[str, Any]:
    """Run Step 4 EDA, generate visualizations, and save summary JSON."""
    config = load_config(config_path)
    raw_csv_path = (
        resolve_path(config["paths"]["raw_data_dir"]) / config["dataset"]["raw_filename"]
    )
    df = load_dataset(raw_csv_path)

    numeric_cols = list(config["preprocessing"]["numeric_features"])
    target_col = config["dataset"]["target_column"]
    mode_cols = list(config["dataset"]["failure_mode_columns"])

    eda_dir = resolve_path(config["paths"]["experiment_results_dir"]) / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    univariate_stats = compute_univariate_stats(df, numeric_cols)
    type_counts = {str(k): int(v) for k, v in df["Type"].value_counts().items()}
    failure_rate_by_type = {
        str(k): round(float(v) * 100.0, 4)
        for k, v in df.groupby("Type")[target_col].mean().items()
    }
    bivariate_means = {
        str(int(failure_val)): {
            col: round(float(val), 4) for col, val in row.items()
        }
        for failure_val, row in df.groupby(target_col)[numeric_cols].mean().iterrows()
    }
    outlier_summary = detect_iqr_outliers(df, numeric_cols)

    plot_paths = {
        "failure_distribution": eda_dir / "failure_distribution.png",
        "sensor_distributions": eda_dir / "sensor_distributions.png",
        "sensor_boxplots_by_failure": eda_dir / "sensor_boxplots_by_failure.png",
        "correlation_heatmap": eda_dir / "correlation_heatmap.png",
        "feature_relationships": eda_dir / "feature_relationships.png",
    }

    _save_failure_distribution_plot(df, mode_cols, plot_paths["failure_distribution"])
    _save_sensor_distributions_plot(df, numeric_cols, plot_paths["sensor_distributions"])
    _save_boxplots_by_failure(df, numeric_cols, plot_paths["sensor_boxplots_by_failure"])
    corr_df = _save_correlation_heatmap(
        df, numeric_cols + [target_col], plot_paths["correlation_heatmap"]
    )
    _save_feature_relationships_plot(df, plot_paths["feature_relationships"])

    summary = {
        "dataset": config["dataset"]["name"],
        "univariate_numeric": univariate_stats,
        "type_distribution": type_counts,
        "failure_rate_pct_by_type": failure_rate_by_type,
        "bivariate_mean_by_failure": bivariate_means,
        "iqr_outliers": outlier_summary,
        "outlier_policy": (
            "Retained all IQR-flagged sensor extremes because high torque, extreme RPM, "
            "and high tool wear correspond to genuine failure regimes."
        ),
        "correlation_with_target": {
            col: round(float(corr_df.loc[col, target_col]), 4)
            for col in numeric_cols
        },
        "correlation_matrix": {
            row_col: {col: round(float(corr_df.loc[row_col, col]), 4) for col in corr_df.columns}
            for row_col in corr_df.index
        },
        "plots": {name: str(path) for name, path in plot_paths.items()},
    }

    summary_path = resolve_path(config["paths"]["experiment_results_dir"]) / "step4_eda_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"EDA plots generated in: {eda_dir}")
    print(f"Failure rate (%) by Type: {failure_rate_by_type}")
    print(f"Correlation with Machine failure: {summary['correlation_with_target']}")
    print(f"EDA Summary Saved To: {summary_path}")
    return summary


if __name__ == "__main__":
    run_eda()
