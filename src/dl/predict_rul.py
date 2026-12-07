"""PHASE 2: Remaining Useful Life (RUL) Inference Wrapper for Sequential Engine Data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from src.dl.collect_cmapss import load_cmapss_fd001
from src.utils.config import load_config, resolve_path


def _classify_health_status(rul: float) -> str:
    """Map predicted Remaining Useful Life (cycles) to maintenance health status."""
    if rul <= 25.0:
        return "CRITICAL"
    if rul <= 60.0:
        return "WARNING"
    return "HEALTHY"


class PredictIQRULPredictor:
    """Load saved Phase 2 DL model + scaler and estimate engine Remaining Useful Life."""

    def __init__(
        self,
        version: str | None = None,
        model_type: str | None = None,
        config_path: Path | None = None,
    ) -> None:
        config = load_config(config_path)
        models_root = resolve_path(config["paths"]["models_dir"])

        target_ver = version
        if target_ver is None:
            latest_file = models_root / "latest_dl_version.txt"
            if not latest_file.is_file():
                raise FileNotFoundError(f"Missing latest_dl_version.txt in {models_root}")
            target_ver = latest_file.read_text(encoding="utf-8").strip()

        dl_dir = models_root / f"dl_v{target_ver}"
        self.model_config = json.loads((dl_dir / "model_config.json").read_text(encoding="utf-8"))
        self.model_version_info = json.loads(
            (dl_dir / "model_version.json").read_text(encoding="utf-8")
        )

        chosen = model_type or self.model_config["selected_model"]
        if chosen not in {"ANN", "LSTM"}:
            raise ValueError(f"model_type must be 'ANN' or 'LSTM', got {chosen}")
        self.model_name = chosen

        model_file = "lstm_model.keras" if chosen == "LSTM" else "ann_model.keras"
        self.model = keras.models.load_model(dl_dir / model_file)

        scaler_path = resolve_path(config["phase2"]["scalers_dir"]) / "cmapss_fd001_scaler.joblib"
        self.scaler = joblib.load(scaler_path)
        self.selected_features: list[str] = list(self.model_config["selected_features"])
        self.window_size: int = int(self.model_config["window_size"])
        self.model_version: str = str(self.model_version_info["model_version"])

    def predict_engine_rul(self, sequence_df: pd.DataFrame) -> dict[str, Any]:
        """Predict RUL for a single engine's chronological sensor DataFrame."""
        if not isinstance(sequence_df, pd.DataFrame) or sequence_df.empty:
            raise ValueError("sequence_df must be a non-empty pandas DataFrame.")

        missing = [col for col in self.selected_features if col not in sequence_df.columns]
        if missing:
            raise ValueError(f"Missing required sensor features: {missing}")

        ordered = (
            sequence_df.sort_values("cycle")
            if "cycle" in sequence_df.columns
            else sequence_df
        )
        if self.model_name == "LSTM" and len(ordered) < self.window_size:
            raise ValueError(
                f"LSTM requires at least {self.window_size} cycles; received {len(ordered)}."
            )

        scaled_values = self.scaler.transform(
            ordered[self.selected_features].to_numpy(dtype=np.float32)
        )

        if self.model_name == "LSTM":
            model_input = scaled_values[-self.window_size :][np.newaxis, :, :]
        else:
            model_input = scaled_values[-1:, :]

        raw_pred = float(self.model.predict(model_input, verbose=0).reshape(-1)[0])
        predicted_rul = round(max(0.0, raw_pred), 2)

        return {
            "predicted_rul": predicted_rul,
            "health_status": _classify_health_status(predicted_rul),
            "model_name": self.model_name,
            "model_version": self.model_version,
            "cycles_observed": int(len(ordered)),
        }


def main() -> None:
    """Smoke-test RUL inference on sample engines from test_FD001.txt."""
    config = load_config()
    raw_dir = resolve_path(config["phase2"]["raw_dir"])
    _, test_df, rul_df = load_cmapss_fd001(raw_dir)

    predictor = PredictIQRULPredictor()
    samples = []
    for unit_id in (1, 20, 34, 81):
        engine_df = test_df[test_df["unit_id"] == unit_id]
        actual_rul = int(rul_df.iloc[unit_id - 1]["RUL"])
        pred = predictor.predict_engine_rul(engine_df)
        pred["unit_id"] = unit_id
        pred["actual_rul_raw"] = actual_rul
        samples.append(pred)

    print(json.dumps(samples, indent=2))


if __name__ == "__main__":
    main()
