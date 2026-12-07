"""STEP 14: Production Inference Wrapper for PredictIQ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.ml.model_registry import load_model_bundle

ALLOWED_TYPES = {"L", "M", "H"}


def _classify_risk(probability: float) -> str:
    """Map predicted failure probability to an actionable maintenance risk tier."""
    if probability >= 0.70:
        return "HIGH"
    if probability >= 0.35:
        return "MEDIUM"
    return "LOW"


class PredictIQPredictor:
    """Load a versioned PredictIQ model bundle and score industrial sensor readings."""

    def __init__(self, version: str | None = None, config_path: Path | None = None) -> None:
        bundle = load_model_bundle(version=version, config_path=config_path)
        self.full_pipeline = bundle["full_pipeline"]
        self.feature_metadata = bundle["feature_metadata"]
        self.model_version_info = bundle["model_version"]
        self.raw_input_features: list[str] = list(self.feature_metadata["raw_input_features"])
        self.model_name: str = str(self.model_version_info["model_name"])
        self.model_version: str = str(self.model_version_info["model_version"])

    def _validate_and_prepare(
        self,
        records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    ) -> pd.DataFrame:
        """Convert input payload into a validated DataFrame of raw sensor features."""
        if isinstance(records, dict):
            df = pd.DataFrame([records])
        elif isinstance(records, list):
            if not records:
                raise ValueError("Input records list cannot be empty.")
            df = pd.DataFrame(records)
        elif isinstance(records, pd.DataFrame):
            if records.empty:
                raise ValueError("Input DataFrame cannot be empty.")
            df = records.copy()
        else:
            raise TypeError("records must be a dict, list of dicts, or pandas DataFrame.")

        missing = [col for col in self.raw_input_features if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required sensor features: {missing}")

        df = df[self.raw_input_features].copy()
        invalid_types = set(df["Type"].dropna().astype(str)) - ALLOWED_TYPES
        if invalid_types:
            raise ValueError(
                f"Invalid 'Type' values {sorted(invalid_types)}; expected subset of {sorted(ALLOWED_TYPES)}."
            )

        numeric_cols = [col for col in self.raw_input_features if col != "Type"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="raise")

        return df

    def predict(
        self,
        records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    ) -> list[dict[str, Any]]:
        """Return failure prediction, probability, risk tier, and model version per record."""
        df = self._validate_and_prepare(records)
        preds = self.full_pipeline.predict(df)
        probs = self.full_pipeline.predict_proba(df)[:, 1]

        results: list[dict[str, Any]] = []
        for pred, prob in zip(preds, probs, strict=True):
            prob_val = round(float(prob), 6)
            results.append(
                {
                    "prediction": int(pred),
                    "failure_probability": prob_val,
                    "risk_level": _classify_risk(prob_val),
                    "model_name": self.model_name,
                    "model_version": self.model_version,
                }
            )
        return results


def main() -> None:
    """Run an inference smoke test on sample normal and high-stress sensor inputs."""
    predictor = PredictIQPredictor()
    samples = [
        {
            "Type": "M",
            "Air temperature [K]": 298.1,
            "Process temperature [K]": 308.6,
            "Rotational speed [rpm]": 1551,
            "Torque [Nm]": 42.8,
            "Tool wear [min]": 10,
        },
        {
            "Type": "L",
            "Air temperature [K]": 303.2,
            "Process temperature [K]": 311.5,
            "Rotational speed [rpm]": 1320,
            "Torque [Nm]": 65.4,
            "Tool wear [min]": 225,
        },
    ]
    outputs = predictor.predict(samples)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
