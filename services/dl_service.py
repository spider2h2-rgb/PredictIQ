"""Dedicated Phase 2 DL Remaining Useful Life (RUL) service (NASA C-MAPSS FD001)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from django.conf import settings

if TYPE_CHECKING:
    from src.dl.predict_rul import PredictIQRULPredictor

logger = logging.getLogger("predictiq.dl_service")

_DL_PREDICTORS: dict[str, PredictIQRULPredictor] = {}


def get_dl_predictor(model_type: str | None = None) -> PredictIQRULPredictor:
    """Load and cache the saved Phase 2 DL RUL model and scaler once per model type."""
    key = (model_type or "DEFAULT").upper()
    if key not in _DL_PREDICTORS:
        from src.dl.predict_rul import PredictIQRULPredictor

        chosen = None if key == "DEFAULT" else key
        _DL_PREDICTORS[key] = PredictIQRULPredictor(model_type=chosen)
        logger.info(
            "Loaded DL RUL predictor: %s (%s)",
            _DL_PREDICTORS[key].model_name,
            _DL_PREDICTORS[key].model_version,
        )
    return _DL_PREDICTORS[key]


def _classify_rul_health(rul: float) -> str:
    """Classify machine health from predicted RUL cycles using configured thresholds."""
    thresholds = settings.ALERT_THRESHOLDS
    if rul <= thresholds["dl_critical_rul"]:
        return "CRITICAL"
    if rul <= thresholds["dl_warning_rul"]:
        return "WARNING"
    return "HEALTHY"


def load_sample_cmapss_sequence(engine_id: int, max_cycles: int | None = None) -> dict[str, Any]:
    """Load real sequential sensor cycles for an engine ID (1-100) from test_FD001.txt."""
    from src.dl.collect_cmapss import load_cmapss_fd001
    from src.utils.config import load_config, resolve_path

    config = load_config()
    raw_dir = resolve_path(config["phase2"]["raw_dir"])
    _, test_df, rul_df = load_cmapss_fd001(raw_dir)

    if engine_id < 1 or engine_id > int(test_df["unit_id"].nunique()):
        raise ValueError("engine_id must be between 1 and 100 for NASA C-MAPSS FD001.")

    engine_df = test_df[test_df["unit_id"] == engine_id].sort_values("cycle")
    if max_cycles is not None and max_cycles > 0:
        engine_df = engine_df.tail(max_cycles)

    predictor = get_dl_predictor()
    cols = ["cycle"] + predictor.selected_features
    records = engine_df[cols].to_dict(orient="records")
    actual_rul = int(rul_df.iloc[engine_id - 1]["RUL"])

    return {
        "engine_id": engine_id,
        "window_size_required": predictor.window_size,
        "cycles_count": len(records),
        "selected_features": predictor.selected_features,
        "actual_rul_reference": actual_rul,
        "sequence": records,
    }


def predict_engine_rul_from_sequence(
    sequence: list[dict[str, Any]],
    model_type: str | None = None,
) -> dict[str, Any]:
    """Run Phase 2 DL RUL regression on a validated sequential sensor payload."""
    import pandas as pd

    if not isinstance(sequence, list) or not sequence:
        raise ValueError("sequence must be a non-empty list of sensor cycle objects.")

    predictor = get_dl_predictor(model_type=model_type)
    seq_df = pd.DataFrame(sequence)

    missing = [col for col in predictor.selected_features if col not in seq_df.columns]
    if missing:
        raise ValueError(f"Missing required C-MAPSS features: {missing}")

    if predictor.model_name == "LSTM" and len(seq_df) < predictor.window_size:
        raise ValueError(
            f"LSTM requires at least {predictor.window_size} chronological cycles; got {len(seq_df)}."
        )

    result = predictor.predict_engine_rul(seq_df)
    predicted_rul = float(result["predicted_rul"])
    health_status = _classify_rul_health(predicted_rul)

    return {
        "task_type": "DL_RUL",
        "predicted_rul": predicted_rul,
        "rul_unit": "cycles",
        "health_status": health_status,
        "model_name": result["model_name"],
        "model_version": result["model_version"],
        "cycles_observed": result["cycles_observed"],
    }
