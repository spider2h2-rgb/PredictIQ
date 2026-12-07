"""End-to-end leak-free Scikit-learn pipeline builder."""

from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline

from src.data.preprocess import build_preprocessor
from src.features.engineer import SensorFeatureEngineer


def build_full_pipeline(
    estimator: Any,
    selected_engineered_features: list[str],
    base_numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Assemble feature engineering, ColumnTransformer preprocessing, and classifier."""
    final_numeric_features = list(base_numeric_features) + [
        col for col in selected_engineered_features if col not in base_numeric_features
    ]
    preprocessor = build_preprocessor(
        numeric_features=final_numeric_features,
        categorical_features=list(categorical_features),
    )

    return Pipeline(
        steps=[
            (
                "feature_engineer",
                SensorFeatureEngineer(
                    selected_engineered_features=list(selected_engineered_features)
                ),
            ),
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


def get_transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Extract post-preprocessing feature names from a fitted full pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    return [str(name) for name in preprocessor.get_feature_names_out()]
