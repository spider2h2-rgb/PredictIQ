"""PHASE 2 STEP 1: Deep Learning Environment & Hardware Verification."""

from __future__ import annotations

import json
from pathlib import Path
import platform
from typing import Any

import tensorflow as tf

from src.utils.config import load_config, resolve_path


def run_dl_env_setup(config_path: Path | None = None) -> dict[str, Any]:
    """Verify Phase 1 artifacts, TensorFlow/Keras installation, and CPU/GPU devices."""
    config = load_config(config_path)
    p2_cfg = config["phase2"]

    phase1_version_path = (
        resolve_path(config["paths"]["models_dir"])
        / f"v{config['modeling']['model_version']}"
        / "model_version.json"
    )
    phase1_verified = phase1_version_path.is_file()

    gpus = tf.config.list_physical_devices("GPU")
    cpus = tf.config.list_physical_devices("CPU")

    keras_version = getattr(tf.keras, "__version__", "unknown")
    try:
        import keras

        keras_version = getattr(keras, "__version__", keras_version)
    except ImportError:
        pass

    report = {
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "keras_version": str(keras_version),
        "gpu_available": len(gpus) > 0,
        "gpu_devices": [d.name for d in gpus],
        "cpu_devices": [d.name for d in cpus],
        "phase1_artifacts_verified": phase1_verified,
        "phase1_version_manifest": str(phase1_version_path),
    }

    results_dir = resolve_path(p2_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "step1_dl_env_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"Python: {report['python_version']} | TensorFlow: {report['tensorflow_version']} | Keras: {report['keras_version']}")
    print(f"GPUs detected: {len(gpus)} {report['gpu_devices']} | CPUs: {len(cpus)}")
    print(f"Phase 1 artifacts verified: {phase1_verified}")
    print(f"DL Environment Report Saved To: {report_path}")
    return report


if __name__ == "__main__":
    run_dl_env_setup()
