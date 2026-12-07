"""Verification tests for Phase 1 Step 1 (Project Setup)."""

from importlib import import_module
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_expected_directories_exist() -> None:
    """Verify that all required ML, Django, and Tailwind directories are present."""
    expected_dirs = [
        "data/raw",
        "data/processed",
        "notebooks",
        "src/data",
        "src/features",
        "src/ml",
        "src/explainability",
        "src/utils",
        "artifacts/models",
        "artifacts/experiment_results",
        "tests",
        "configs",
        "config",
        "templates",
        "static/src",
    ]
    for rel_path in expected_dirs:
        assert (PROJECT_ROOT / rel_path).is_dir(), f"Missing directory: {rel_path}"


def test_config_yaml_loads() -> None:
    """Verify configs/config.yaml loads and contains required keys."""
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    assert config_path.is_file(), "configs/config.yaml is missing"

    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    assert config["project"]["name"] == "PredictIQ"
    assert config["project"]["random_state"] == 42
    for key in ("raw_data_dir", "processed_data_dir", "models_dir", "experiment_results_dir"):
        assert key in config["paths"], f"Missing path key: {key}"


def test_tailwind_template_setup_exists() -> None:
    """Verify Tailwind source, compiled CSS, and base template exist."""
    base_html = PROJECT_ROOT / "templates" / "base.html"
    input_css = PROJECT_ROOT / "static" / "src" / "input.css"
    output_css = PROJECT_ROOT / "static" / "css" / "output.css"

    assert base_html.is_file(), "templates/base.html is missing"
    assert input_css.is_file(), "static/src/input.css is missing"
    assert output_css.is_file(), "static/css/output.css is missing"
    assert output_css.stat().st_size > 0, "static/css/output.css is empty"


def test_core_dependencies_importable() -> None:
    """Verify that core ML, Django, and testing libraries can be imported cleanly."""
    modules = [
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
        "seaborn",
        "sklearn",
        "xgboost",
        "shap",
        "joblib",
        "jupyter",
        "ipykernel",
        "yaml",
        "requests",
        "pytest",
        "django",
    ]
    for mod_name in modules:
        assert import_module(mod_name) is not None
