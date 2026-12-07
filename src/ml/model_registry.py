"""STEP 14: Versioned Model, Pipeline, Metadata, and Evaluation Artifact Registry."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import json
from pathlib import Path
import platform
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from src.utils.config import load_config, resolve_path


def _sha256_file(path: Path) -> str | None:
    """Compute SHA-256 digest of a file if it exists."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get_library_versions() -> dict[str, str]:
    """Collect installed versions of core ML libraries for reproducibility."""
    versions = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scikit-learn", "xgboost", "shap", "joblib"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "unknown"
    return versions


def _to_json_safe(obj: Any) -> Any:
    """Convert non-JSON-native scalar objects cleanly."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def save_model_bundle(
    pipeline: Pipeline,
    model_name: str,
    version: str,
    config: dict[str, Any],
    feature_metadata: dict[str, Any],
    evaluation_results: dict[str, Any],
    raw_csv_path: Path,
    hyperparameters: dict[str, Any],
) -> Path:
    """Persist the selected model, preprocessing pipeline, metadata, config, and version."""
    models_root = resolve_path(config["paths"]["models_dir"])
    version_dir = models_root / f"v{version}"
    version_dir.mkdir(parents=True, exist_ok=True)

    preprocessing_pipeline = Pipeline(
        steps=[
            ("feature_engineer", pipeline.named_steps["feature_engineer"]),
            ("preprocessor", pipeline.named_steps["preprocessor"]),
        ]
    )
    classifier = pipeline.named_steps["classifier"]

    full_pipeline_path = version_dir / "full_pipeline.joblib"
    prep_pipeline_path = version_dir / "preprocessing_pipeline.joblib"
    model_path = version_dir / "model.joblib"

    joblib.dump(pipeline, full_pipeline_path)
    joblib.dump(preprocessing_pipeline, prep_pipeline_path)
    joblib.dump(classifier, model_path)

    feature_meta_path = version_dir / "feature_metadata.json"
    with feature_meta_path.open("w", encoding="utf-8") as fh:
        json.dump(_to_json_safe(feature_metadata), fh, indent=2)

    model_config = {
        "model_name": model_name,
        "model_version": version,
        "random_state": int(config["project"]["random_state"]),
        "hyperparameters": _to_json_safe(hyperparameters),
        "preprocessing": _to_json_safe(config["preprocessing"]),
        "modeling": _to_json_safe(config["modeling"]),
        "library_versions": _get_library_versions(),
    }
    model_config_path = version_dir / "model_config.json"
    with model_config_path.open("w", encoding="utf-8") as fh:
        json.dump(model_config, fh, indent=2)

    eval_path = version_dir / "evaluation_results.json"
    with eval_path.open("w", encoding="utf-8") as fh:
        json.dump(_to_json_safe(evaluation_results), fh, indent=2)

    version_manifest = {
        "model_name": model_name,
        "model_version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dataset_path": str(raw_csv_path),
        "raw_dataset_sha256": _sha256_file(raw_csv_path),
        "artifacts": [
            "full_pipeline.joblib",
            "preprocessing_pipeline.joblib",
            "model.joblib",
            "feature_metadata.json",
            "model_config.json",
            "evaluation_results.json",
            "model_version.json",
        ],
    }
    version_manifest_path = version_dir / "model_version.json"
    with version_manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(version_manifest, fh, indent=2)

    latest_file = models_root / "latest_version.txt"
    latest_file.write_text(version, encoding="utf-8")

    return version_dir


def load_model_bundle(
    version: str | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Load saved versioned model bundle, preprocessing pipeline, and metadata."""
    config = load_config(config_path)
    models_root = resolve_path(config["paths"]["models_dir"])

    target_version = version
    if target_version is None:
        latest_file = models_root / "latest_version.txt"
        if not latest_file.is_file():
            raise FileNotFoundError(f"No latest_version.txt found in {models_root}")
        target_version = latest_file.read_text(encoding="utf-8").strip()

    version_dir = models_root / f"v{target_version}"
    if not version_dir.is_dir():
        raise FileNotFoundError(f"Model version directory not found: {version_dir}")

    return {
        "version_dir": version_dir,
        "full_pipeline": joblib.load(version_dir / "full_pipeline.joblib"),
        "preprocessing_pipeline": joblib.load(version_dir / "preprocessing_pipeline.joblib"),
        "model": joblib.load(version_dir / "model.joblib"),
        "feature_metadata": json.loads(
            (version_dir / "feature_metadata.json").read_text(encoding="utf-8")
        ),
        "model_config": json.loads(
            (version_dir / "model_config.json").read_text(encoding="utf-8")
        ),
        "evaluation_results": json.loads(
            (version_dir / "evaluation_results.json").read_text(encoding="utf-8")
        ),
        "model_version": json.loads(
            (version_dir / "model_version.json").read_text(encoding="utf-8")
        ),
    }
