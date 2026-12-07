"""STEP 6: Physics-Grounded Feature Engineering and Train-Only Feature Selection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif

from src.data.preprocess import load_processed_splits
from src.utils.config import load_config, resolve_path

ENGINEERED_FEATURE_DOCS: dict[str, dict[str, str]] = {
    "temp_diff_K": {
        "formula": "Process temperature [K] - Air temperature [K]",
        "justification": (
            "Thermal differential governing heat transfer; low temperature delta under high "
            "torque drives Heat Dissipation Failure (HDF)."
        ),
    },
    "power_W": {
        "formula": "Torque [Nm] * Rotational speed [rpm] * (2 * pi / 60)",
        "justification": (
            "Mechanical shaft power in Watts (P = tau * omega); extreme low or high power "
            "directly governs Power Failure (PWF)."
        ),
    },
    "overstrain_Nm_min": {
        "formula": "Torque [Nm] * Tool wear [min]",
        "justification": (
            "Cumulative mechanical overstrain product; directly drives Overstrain Failure (OSF)."
        ),
    },
    "temp_ratio": {
        "formula": "Process temperature [K] / Air temperature [K]",
        "justification": (
            "Candidate dimensionless thermal ratio evaluated against temp_diff_K for redundancy."
        ),
    },
    "torque_speed_ratio": {
        "formula": "Torque [Nm] / Rotational speed [rpm]",
        "justification": (
            "Candidate mechanical load-to-speed ratio evaluated for collinearity with Torque [Nm]."
        ),
    },
}

CANDIDATE_PRIORITY_ORDER = [
    "temp_diff_K",
    "power_W",
    "overstrain_Nm_min",
    "temp_ratio",
    "torque_speed_ratio",
]


def compute_candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all candidate physics-based engineered features on a DataFrame copy."""
    out = df.copy()
    air_t = out["Air temperature [K]"].astype(float)
    proc_t = out["Process temperature [K]"].astype(float)
    rpm = out["Rotational speed [rpm]"].astype(float)
    torque = out["Torque [Nm]"].astype(float)
    wear = out["Tool wear [min]"].astype(float)

    safe_rpm = rpm.replace(0.0, np.nan)
    safe_air_t = air_t.replace(0.0, np.nan)

    out["temp_diff_K"] = proc_t - air_t
    out["power_W"] = torque * rpm * (2.0 * math.pi / 60.0)
    out["overstrain_Nm_min"] = torque * wear
    out["temp_ratio"] = proc_t / safe_air_t
    out["torque_speed_ratio"] = torque / safe_rpm
    return out


class SensorFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer that adds selected physics-based sensor features."""

    def __init__(self, selected_engineered_features: list[str] | None = None) -> None:
        self.selected_engineered_features = selected_engineered_features

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "SensorFeatureEngineer":
        """Learn input column ordering without computing dataset-level statistics."""
        self.input_features_in_ = list(X.columns) if isinstance(X, pd.DataFrame) else []
        if self.selected_engineered_features is None:
            self.selected_features_ = list(CANDIDATE_PRIORITY_ORDER)
        else:
            unknown = [
                col for col in self.selected_engineered_features if col not in ENGINEERED_FEATURE_DOCS
            ]
            if unknown:
                raise ValueError(f"Unknown engineered features requested: {unknown}")
            self.selected_features_ = list(self.selected_engineered_features)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of X enriched with the configured engineered features."""
        if not isinstance(X, pd.DataFrame):
            X_df = pd.DataFrame(X, columns=self.input_features_in_)
        else:
            X_df = X.copy()

        selected = (
            self.selected_features_
            if hasattr(self, "selected_features_")
            else (
                list(self.selected_engineered_features)
                if self.selected_engineered_features is not None
                else list(CANDIDATE_PRIORITY_ORDER)
            )
        )
        computed = compute_candidate_features(X_df)
        base_cols = list(X_df.columns)
        ordered_cols = base_cols + [col for col in selected if col not in base_cols]
        return computed[ordered_cols]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output feature names for Scikit-learn Pipeline introspection."""
        base_cols = (
            list(input_features)
            if input_features is not None
            else list(getattr(self, "input_features_in_", []))
        )
        selected = getattr(
            self,
            "selected_features_",
            list(self.selected_engineered_features or CANDIDATE_PRIORITY_ORDER),
        )
        ordered = base_cols + [col for col in selected if col not in base_cols]
        return np.asarray(ordered, dtype=object)


def select_engineered_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_base_features: list[str],
    correlation_threshold: float = 0.95,
    random_state: int = 42,
) -> dict[str, Any]:
    """Select non-redundant engineered features strictly on X_train and y_train."""
    enriched_train = compute_candidate_features(X_train)
    all_numeric_cols = list(numeric_base_features) + list(CANDIDATE_PRIORITY_ORDER)

    corr_matrix = enriched_train[all_numeric_cols].corr(method="pearson")
    mi_values = mutual_info_classif(
        enriched_train[all_numeric_cols],
        y_train,
        random_state=random_state,
    )
    mi_scores = {
        col: round(float(score), 6) for col, score in zip(all_numeric_cols, mi_values, strict=True)
    }
    target_corr = {
        col: round(float(enriched_train[col].corr(y_train)), 4) for col in all_numeric_cols
    }

    retained_numeric = list(numeric_base_features)
    selected_engineered: list[str] = []
    dropped_engineered: dict[str, dict[str, Any]] = {}

    for candidate in CANDIDATE_PRIORITY_ORDER:
        max_corr = 0.0
        max_corr_with = ""
        for existing in retained_numeric:
            corr_val = abs(float(corr_matrix.loc[candidate, existing]))
            if corr_val > max_corr:
                max_corr = corr_val
                max_corr_with = existing

        if max_corr > correlation_threshold:
            dropped_engineered[candidate] = {
                "reason": (
                    f"Redundant high collinearity (|r|={max_corr:.4f} > {correlation_threshold}) "
                    f"with '{max_corr_with}'."
                ),
                "max_abs_corr": round(max_corr, 4),
                "correlated_with": max_corr_with,
                "mutual_information": mi_scores[candidate],
            }
        else:
            retained_numeric.append(candidate)
            selected_engineered.append(candidate)

    return {
        "selected_engineered_features": selected_engineered,
        "dropped_engineered_features": dropped_engineered,
        "final_numeric_features": retained_numeric,
        "mutual_information_scores": mi_scores,
        "target_correlations": target_corr,
        "correlation_matrix": corr_matrix,
    }


def _save_engineered_correlation_plot(
    corr_matrix: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save correlation heatmap covering base numeric and candidate engineered features."""
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Train-Set Correlation Matrix: Base + Candidate Engineered Features")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_feature_engineering(config_path: Path | None = None) -> dict[str, Any]:
    """Run Step 6 feature analysis, train-only selection, and save report/heatmap."""
    config = load_config(config_path)
    X_train, _, _, y_train, _, _ = load_processed_splits(config)

    numeric_base = list(config["preprocessing"]["numeric_features"])
    categorical_base = list(config["preprocessing"]["categorical_features"])
    threshold = float(config["feature_engineering"]["correlation_threshold"])
    random_state = int(config["project"]["random_state"])

    selection = select_engineered_features(
        X_train=X_train,
        y_train=y_train,
        numeric_base_features=numeric_base,
        correlation_threshold=threshold,
        random_state=random_state,
    )

    results_dir = resolve_path(config["paths"]["experiment_results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = results_dir / "step6_engineered_correlations.png"
    corr_df: pd.DataFrame = selection.pop("correlation_matrix")
    _save_engineered_correlation_plot(corr_df, heatmap_path)

    report = {
        "correlation_threshold": threshold,
        "engineered_feature_docs": ENGINEERED_FEATURE_DOCS,
        "selected_engineered_features": selection["selected_engineered_features"],
        "dropped_engineered_features": selection["dropped_engineered_features"],
        "final_numeric_features": selection["final_numeric_features"],
        "final_categorical_features": categorical_base,
        "mutual_information_scores": selection["mutual_information_scores"],
        "target_correlations": selection["target_correlations"],
        "correlation_matrix": {
            row_col: {col: round(float(corr_df.loc[row_col, col]), 4) for col in corr_df.columns}
            for row_col in corr_df.index
        },
        "correlation_plot_path": str(heatmap_path),
    }

    report_path = results_dir / "step6_feature_engineering_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"Selected Engineered Features: {report['selected_engineered_features']}")
    print(f"Dropped Engineered Features: {list(report['dropped_engineered_features'].keys())}")
    print(f"Correlation Heatmap Saved To: {heatmap_path}")
    print(f"Feature Engineering Report Saved To: {report_path}")
    return report


if __name__ == "__main__":
    run_feature_engineering()
