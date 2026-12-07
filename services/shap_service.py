"""Dedicated SHAP Explainability service for Phase 1 ML failure predictions."""

from __future__ import annotations

import json
import logging
from typing import Any

from src.utils.config import load_config, resolve_path

logger = logging.getLogger("predictiq.shap_service")

MODEL_LIMITATIONS_NOTE = (
    "SHAP values explain local feature contributions relative to the training distribution "
    "of the AI4I 2020 synthetic industrial dataset (10,000 records, 3.39% failures). "
    "Contributions reflect model associations rather than guaranteed physical causality, "
    "and do not account for unmeasured maintenance or environmental factors."
)

_SHAP_CONTEXT: dict[str, Any] | None = None


def _get_shap_context() -> dict[str, Any]:
    """Load and cache the saved ML bundle and SHAP explainer."""
    global _SHAP_CONTEXT
    if _SHAP_CONTEXT is None:
        import pandas as pd
        import shap
        from sklearn.linear_model import LogisticRegression

        from src.ml.model_registry import load_model_bundle

        bundle = load_model_bundle()
        prep_pipeline = bundle["preprocessing_pipeline"]
        model = bundle["model"]
        feature_names = list(bundle["feature_metadata"]["transformed_feature_names"])

        if isinstance(model, LogisticRegression):
            config = load_config()
            train_path = resolve_path(config["paths"]["processed_data_dir"]) / "train.csv"
            train_df = pd.read_csv(train_path)[bundle["feature_metadata"]["raw_input_features"]]
            train_t = pd.DataFrame(prep_pipeline.transform(train_df), columns=feature_names)
            explainer = shap.LinearExplainer(model, train_t)
            explainer_type = "LinearExplainer"
        else:
            explainer = shap.TreeExplainer(model)
            explainer_type = "TreeExplainer"

        _SHAP_CONTEXT = {
            "prep_pipeline": prep_pipeline,
            "explainer": explainer,
            "explainer_type": explainer_type,
            "feature_names": feature_names,
        }
        logger.info("Initialized SHAP %s for %s", explainer_type, bundle["model_version"]["model_name"])
    return _SHAP_CONTEXT


def explain_ml_prediction(canonical_input: dict[str, Any]) -> dict[str, Any]:
    """Compute local SHAP feature attributions for a single canonical AI4I sensor input."""
    import numpy as np
    import pandas as pd

    ctx = _get_shap_context()
    feature_names = ctx["feature_names"]
    df = pd.DataFrame([canonical_input])
    X_t = pd.DataFrame(ctx["prep_pipeline"].transform(df), columns=feature_names)

    raw_exp = ctx["explainer"](X_t)
    pos_exp = raw_exp[:, :, 1] if raw_exp.values.ndim == 3 else raw_exp

    shap_vals = pos_exp.values[0]
    transformed_vals = pos_exp.data[0]
    base_val = pos_exp.base_values[0]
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
                "direction": "increases_risk" if float(sval) >= 0.0 else "decreases_risk",
            }
            for fname, sval, tval in zip(feature_names, shap_vals, transformed_vals, strict=True)
        ],
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )

    return {
        "explainer_type": ctx["explainer_type"],
        "base_value": round(base_val, 6),
        "contributions": contributions,
        "limitations_note": MODEL_LIMITATIONS_NOTE,
    }


def get_global_shap_summary() -> dict[str, Any]:
    """Load saved Phase 1 global SHAP feature importance summary from disk."""
    config = load_config()
    summary_path = (
        resolve_path(config["paths"]["experiment_results_dir"]) / "step13_shap_summary.json"
    )
    if not summary_path.is_file():
        return {
            "global_feature_importance": [],
            "limitations_note": MODEL_LIMITATIONS_NOTE,
        }
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "model_name": data.get("model_name"),
        "model_version": data.get("model_version"),
        "explainer_type": data.get("explainer_type"),
        "global_feature_importance": data.get("global_feature_importance", []),
        "limitations_note": MODEL_LIMITATIONS_NOTE,
    }
