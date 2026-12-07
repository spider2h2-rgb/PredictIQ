"""STEP 13: Explainable AI (SHAP) Global and Local Failure Explanations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from src.data.preprocess import load_processed_splits
from src.ml.model_registry import load_model_bundle
from src.utils.config import load_config, resolve_path


def _extract_positive_explanation(raw_exp: shap.Explanation) -> shap.Explanation:
    """Normalize SHAP Explanation to 2D positive-class (failure=1) attributions."""
    if raw_exp.values.ndim == 3:
        return raw_exp[:, :, 1]
    return raw_exp


def _save_shap_bar_plot(pos_exp: shap.Explanation, out_path: Path) -> None:
    """Save global mean |SHAP| bar chart."""
    plt.figure(figsize=(9, 5.5))
    shap.plots.bar(pos_exp, max_display=12, show=False)
    fig = plt.gcf()
    fig.suptitle("Global Feature Importance (Mean |SHAP Value|)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def _save_shap_beeswarm_plot(pos_exp: shap.Explanation, out_path: Path) -> None:
    """Save SHAP beeswarm summary plot."""
    plt.figure(figsize=(9.5, 5.8))
    shap.plots.beeswarm(pos_exp, max_display=12, show=False)
    fig = plt.gcf()
    fig.suptitle("SHAP Summary Beeswarm Plot (Failure Class)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def _save_shap_waterfall_plot(
    single_exp: shap.Explanation,
    title: str,
    out_path: Path,
) -> None:
    """Save a local SHAP waterfall explanation plot for one prediction."""
    plt.figure(figsize=(9.5, 5.5))
    shap.plots.waterfall(single_exp, max_display=10, show=False)
    fig = plt.gcf()
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def _summarize_local_case(
    idx: int,
    pos_exp: shap.Explanation,
    X_raw_test: pd.DataFrame,
    y_test: pd.Series,
    probs: np.ndarray,
) -> dict[str, Any]:
    """Build a JSON-serializable summary of a single local SHAP explanation."""
    shap_vals = pos_exp.values[idx]
    feature_names = list(pos_exp.feature_names)
    transformed_vals = pos_exp.data[idx]
    base_val = pos_exp.base_values[idx]
    if hasattr(base_val, "__len__"):
        base_val = float(np.asarray(base_val).ravel()[0])
    else:
        base_val = float(base_val)

    contributions = sorted(
        [
            {
                "feature": str(fname),
                "shap_value": round(float(sval), 6),
                "transformed_value": round(float(tval), 4),
            }
            for fname, sval, tval in zip(feature_names, shap_vals, transformed_vals, strict=True)
        ],
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )

    raw_row = {
        str(k): (v.item() if hasattr(v, "item") else v)
        for k, v in X_raw_test.iloc[idx].to_dict().items()
    }

    return {
        "test_index": int(idx),
        "true_label": int(y_test.iloc[idx]),
        "predicted_probability": round(float(probs[idx]), 6),
        "base_value": round(base_val, 6),
        "raw_sensor_values": raw_row,
        "top_contributions": contributions[:6],
    }


def run_shap_analysis(
    version: str | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Generate global and local SHAP explanations for the saved winning model."""
    config = load_config(config_path)
    bundle = load_model_bundle(version=version, config_path=config_path)
    full_pipeline = bundle["full_pipeline"]
    prep_pipeline = bundle["preprocessing_pipeline"]
    classifier = bundle["model"]
    feature_names = list(bundle["feature_metadata"]["transformed_feature_names"])
    model_name = str(bundle["model_version"]["model_name"])
    model_version = str(bundle["model_version"]["model_version"])

    X_train, _, X_test, _, _, y_test = load_processed_splits(config)

    X_train_t = pd.DataFrame(prep_pipeline.transform(X_train), columns=feature_names)
    X_test_t = pd.DataFrame(prep_pipeline.transform(X_test), columns=feature_names)

    if isinstance(classifier, LogisticRegression):
        explainer = shap.LinearExplainer(classifier, X_train_t)
        explainer_type = "LinearExplainer"
    else:
        explainer = shap.TreeExplainer(classifier)
        explainer_type = "TreeExplainer"

    raw_explanation = explainer(X_test_t)
    pos_exp = _extract_positive_explanation(raw_explanation)

    mean_abs_shap = np.abs(pos_exp.values).mean(axis=0)
    global_importance = sorted(
        [
            {"feature": str(fname), "mean_abs_shap": round(float(val), 6)}
            for fname, val in zip(feature_names, mean_abs_shap, strict=True)
        ],
        key=lambda item: item["mean_abs_shap"],
        reverse=True,
    )

    test_probs = full_pipeline.predict_proba(X_test)[:, 1]
    pos_indices = np.where(y_test.to_numpy() == 1)[0]
    neg_indices = np.where(y_test.to_numpy() == 0)[0]

    failure_idx = (
        int(pos_indices[np.argmax(test_probs[pos_indices])])
        if len(pos_indices) > 0
        else int(np.argmax(test_probs))
    )
    normal_idx = (
        int(neg_indices[np.argmin(test_probs[neg_indices])])
        if len(neg_indices) > 0
        else int(np.argmin(test_probs))
    )

    shap_dir = resolve_path(config["paths"]["experiment_results_dir"]) / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    global_bar_path = shap_dir / "shap_global_importance.png"
    beeswarm_path = shap_dir / "shap_summary_beeswarm.png"
    local_failure_path = shap_dir / "shap_local_failure.png"
    local_normal_path = shap_dir / "shap_local_normal.png"

    _save_shap_bar_plot(pos_exp, global_bar_path)
    _save_shap_beeswarm_plot(pos_exp, beeswarm_path)
    _save_shap_waterfall_plot(
        pos_exp[failure_idx],
        f"Local Failure Explanation (Test #{failure_idx}, P={test_probs[failure_idx]:.3f})",
        local_failure_path,
    )
    _save_shap_waterfall_plot(
        pos_exp[normal_idx],
        f"Local Normal Explanation (Test #{normal_idx}, P={test_probs[normal_idx]:.3f})",
        local_normal_path,
    )

    summary = {
        "model_name": model_name,
        "model_version": model_version,
        "explainer_type": explainer_type,
        "test_samples_explained": int(len(X_test_t)),
        "global_feature_importance": global_importance,
        "local_explanations": {
            "failure_case": _summarize_local_case(
                failure_idx, pos_exp, X_test, y_test, test_probs
            ),
            "normal_case": _summarize_local_case(
                normal_idx, pos_exp, X_test, y_test, test_probs
            ),
        },
        "plots": {
            "global_importance": str(global_bar_path),
            "summary_beeswarm": str(beeswarm_path),
            "local_failure": str(local_failure_path),
            "local_normal": str(local_normal_path),
        },
    }

    summary_path = (
        resolve_path(config["paths"]["experiment_results_dir"]) / "step13_shap_summary.json"
    )
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"SHAP Explainer ({explainer_type}) completed for {model_name} v{model_version}")
    print(f"Top 3 Global Drivers: {global_importance[:3]}")
    print(f"SHAP Summary Saved To: {summary_path}")
    return summary


if __name__ == "__main__":
    run_shap_analysis()
