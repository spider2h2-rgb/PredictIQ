"""Shared YAML configuration and path resolution helpers."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the project YAML configuration file."""
    target_path = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    if not target_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {target_path}")

    with target_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration structure in: {target_path}")
    return config


def resolve_path(path_str: str) -> Path:
    """Resolve a path relative to the PredictIQ project root."""
    candidate = Path(path_str)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate
