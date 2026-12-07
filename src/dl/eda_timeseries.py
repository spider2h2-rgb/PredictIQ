"""PHASE 2 STEP 3: Time-Series Exploratory Data Analysis on NASA C-MAPSS FD001."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.dl.collect_cmapss import load_cmapss_fd001
from src.utils.config import load_config, resolve_path


def run_timeseries_eda(config_path: Path | None = None) -> dict[str, Any]:
    """Analyze FD001 engine lifecycles, sensor variance, operating settings, and degradation trends."""
    config = load_config(config_path)
    p2_cfg = config["phase2"]
    raw_dir = resolve_path(p2_cfg["raw_dir"])
    train_df, test_df, _ = load_cmapss_fd001(raw_dir)

    eda_dir = resolve_path(p2_cfg["results_dir"]) / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    train_with_rul = train_df.copy()
    max_cycles = train_with_rul.groupby("unit_id")["cycle"].transform("max")
    train_with_rul["remaining_cycles"] = max_cycles - train_with_rul["cycle"]

    sensor_cols = [f"sensor_{i}" for i in range(1, 22)]
    op_cols = ["op_setting_1", "op_setting_2", "op_setting_3"]

    sensor_stats: dict[str, dict[str, Any]] = {}
    constant_sensors: list[str] = []
    informative_sensors: list[str] = []

    for col in sensor_cols:
        std_val = float(train_with_rul[col].std())
        n_unique = int(train_with_rul[col].nunique())
        is_low_info = std_val < 1e-3 or n_unique <= 2
        if is_low_info:
            constant_sensors.append(col)
            pearson_r = 0.0
            spearman_r = 0.0
        else:
            informative_sensors.append(col)
            pearson_r = float(train_with_rul[col].corr(train_with_rul["remaining_cycles"], method="pearson"))
            spearman_r = float(train_with_rul[col].corr(train_with_rul["remaining_cycles"], method="spearman"))

        sensor_stats[col] = {
            "mean": round(float(train_with_rul[col].mean()), 6),
            "std": round(std_val, 6),
            "min": round(float(train_with_rul[col].min()), 6),
            "max": round(float(train_with_rul[col].max()), 6),
            "nunique": n_unique,
            "low_information": is_low_info,
            "pearson_with_rul": round(pearson_r, 4),
            "spearman_with_rul": round(spearman_r, 4),
        }

    op_stats: dict[str, dict[str, Any]] = {}
    for col in op_cols:
        op_stats[col] = {
            "mean": round(float(train_with_rul[col].mean()), 6),
            "std": round(float(train_with_rul[col].std()), 6),
            "nunique": int(train_with_rul[col].nunique()),
        }

    # Plot 1: Engine lifecycle distribution (Train vs Test observed cycles)
    train_life = train_df.groupby("unit_id")["cycle"].max()
    test_life = test_df.groupby("unit_id")["cycle"].max()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.histplot(train_life, bins=20, kde=True, color="#0ea5e9", label="Train Run-to-Failure", ax=ax)
    sns.histplot(test_life, bins=20, kde=True, color="#f59e0b", alpha=0.55, label="Test Truncated Cycles", ax=ax)
    ax.set_title("NASA C-MAPSS FD001 Engine Cycle Lengths")
    ax.set_xlabel("Operational Cycles")
    ax.set_ylabel("Engine Count")
    ax.legend()
    fig.tight_layout()
    p1 = eda_dir / "engine_lifecycles_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # Plot 2: Sensor degradation trends across sample engines
    top_sensors = sorted(
        informative_sensors,
        key=lambda c: abs(sensor_stats[c]["spearman_with_rul"]),
        reverse=True,
    )[:6]
    sample_units = [1, 25, 50, 75, 100]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, scol in zip(axes.flatten(), top_sensors, strict=True):
        for uid in sample_units:
            sub = train_with_rul[train_with_rul["unit_id"] == uid]
            ax.plot(sub["cycle"], sub[scol], alpha=0.8, linewidth=1.2, label=f"Engine {uid}")
        ax.set_title(f"{scol} (Spearman={sensor_stats[scol]['spearman_with_rul']:.2f})")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Sensor Reading")
    axes.flatten()[0].legend(fontsize=7.5, loc="best")
    fig.suptitle("Degradation Trends Across Sample Engines (Top 6 Sensors by |Spearman with RUL|)", fontsize=12)
    fig.tight_layout()
    p2 = eda_dir / "sensor_degradation_trends.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # Plot 3: Sensor standard deviation bar chart
    stds = [sensor_stats[c]["std"] for c in sensor_cols]
    colors = ["#ef4444" if sensor_stats[c]["low_information"] else "#10b981" for c in sensor_cols]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(sensor_cols, stds, color=colors)
    ax.set_yscale("log")
    ax.set_title("Sensor Standard Deviation (Log Scale; Red = Constant / Low Information)")
    ax.set_ylabel("Std (log scale)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    p3 = eda_dir / "sensor_variance_analysis.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    # Plot 4: Operating conditions overview
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col in zip(axes, op_cols, strict=True):
        sns.histplot(train_df[col], bins=20, color="#6366f1", ax=ax)
        ax.set_title(f"{col} (std={op_stats[col]['std']:.4f})")
    fig.suptitle("FD001 Operating Settings Overview (Single Operating Regime)", fontsize=12)
    fig.tight_layout()
    p4 = eda_dir / "operating_conditions_overview.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)

    summary = {
        "dataset": p2_cfg["dataset_name"],
        "train_lifecycle_stats": {
            "min": int(train_life.min()),
            "median": float(train_life.median()),
            "mean": round(float(train_life.mean()), 2),
            "max": int(train_life.max()),
        },
        "operating_settings": op_stats,
        "constant_or_low_info_sensors": constant_sensors,
        "informative_sensors": informative_sensors,
        "top_degrading_sensors_by_spearman": top_sensors,
        "sensor_stats": sensor_stats,
        "plots": {
            "engine_lifecycles_distribution": str(p1),
            "sensor_degradation_trends": str(p2),
            "sensor_variance_analysis": str(p3),
            "operating_conditions_overview": str(p4),
        },
    }

    summary_path = resolve_path(p2_cfg["results_dir"]) / "step3_timeseries_eda.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Constant/Low-Info Sensors ({len(constant_sensors)}): {constant_sensors}")
    print(f"Informative Sensors ({len(informative_sensors)}): {informative_sensors}")
    print(f"Top Degrading Sensors: {top_sensors}")
    print(f"Time-Series EDA Summary Saved To: {summary_path}")
    return summary


if __name__ == "__main__":
    run_timeseries_eda()
