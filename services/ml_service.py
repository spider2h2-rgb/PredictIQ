"""Dedicated Phase 1 ML failure classification inference service (AI4I 2020)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from django.conf import settings

if TYPE_CHECKING:
    from src.ml.predict import PredictIQPredictor

logger = logging.getLogger("predictiq.ml_service")

ALLOWED_TYPES = {"L", "M", "H"}
_ML_PREDICTOR: PredictIQPredictor | None = None


def get_ml_predictor() -> PredictIQPredictor:
    """Load and cache the saved Phase 1 ML pipeline once per process."""
    global _ML_PREDICTOR
    if _ML_PREDICTOR is None:
        from src.ml.predict import PredictIQPredictor

        _ML_PREDICTOR = PredictIQPredictor()
        logger.info(
            "Loaded ML predictor: %s v%s",
            _ML_PREDICTOR.model_name,
            _ML_PREDICTOR.model_version,
        )
    return _ML_PREDICTOR


def validate_ai4i_sensor_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate physical AI4I 2020 sensor values and map to canonical model columns."""
    product_type = str(payload.get("product_type", "")).strip().upper()
    if product_type not in ALLOWED_TYPES:
        raise ValueError(f"product_type must be one of {sorted(ALLOWED_TYPES)}.")

    air_t = float(payload["air_temperature_k"])
    proc_t = float(payload["process_temperature_k"])
    rpm = int(payload["rotational_speed_rpm"])
    torque = float(payload["torque_nm"])
    wear = int(payload["tool_wear_min"])

    if not (250.0 < air_t < 350.0):
        raise ValueError("air_temperature_k must be between 250 K and 350 K.")
    if not (250.0 < proc_t < 360.0):
        raise ValueError("process_temperature_k must be between 250 K and 360 K.")
    if proc_t < air_t:
        raise ValueError("process_temperature_k cannot be lower than air_temperature_k.")
    if rpm <= 0:
        raise ValueError("rotational_speed_rpm must be greater than 0.")
    if torque < 0.0:
        raise ValueError("torque_nm cannot be negative.")
    if wear < 0:
        raise ValueError("tool_wear_min cannot be negative.")

    return {
        "Type": product_type,
        "Air temperature [K]": air_t,
        "Process temperature [K]": proc_t,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }


def _classify_ml_health(probability: float | None, predicted_failure: bool) -> str:
    """Classify machine health from ML failure probability using configured thresholds."""
    thresholds = settings.ALERT_THRESHOLDS
    if probability is None:
        return "CRITICAL" if predicted_failure else "HEALTHY"
    if probability >= thresholds["ml_critical_prob"]:
        return "CRITICAL"
    if probability >= thresholds["ml_warning_prob"]:
        return "WARNING"
    return "HEALTHY"


def predict_machine_failure(payload: dict[str, Any]) -> dict[str, Any]:
    """Run Phase 1 ML failure classification without retraining."""
    import pandas as pd

    canonical = validate_ai4i_sensor_payload(payload)
    predictor = get_ml_predictor()

    df = pd.DataFrame([canonical])
    pred_label = int(predictor.full_pipeline.predict(df)[0])

    probability: float | None = None
    if hasattr(predictor.full_pipeline, "predict_proba"):
        probability = round(float(predictor.full_pipeline.predict_proba(df)[0, 1]), 6)

    predicted_failure = bool(pred_label == 1)
    health_status = _classify_ml_health(probability, predicted_failure)

    return {
        "task_type": "ML_FAILURE",
        "predicted_failure": predicted_failure,
        "failure_probability": probability,
        "health_status": health_status,
        "model_name": predictor.model_name,
        "model_version": predictor.model_version,
        "canonical_input": canonical,
    }
