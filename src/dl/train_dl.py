"""PHASE 2 STEPS 5, 6, 7 & 10: Train, Tune, Evaluate, Compare, and Save ANN & LSTM RUL Models."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import json
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.dl.ann import build_ann_model
from src.dl.evaluate_dl import compute_regression_metrics, evaluate_and_compare_models
from src.dl.lstm import build_lstm_model
from src.dl.sequence_preprocessing import prepare_cmapss_datasets
from src.utils.config import load_config, resolve_path


def _sha256_file(path: Path) -> str | None:
    """Compute SHA-256 digest of a dataset file."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _set_seeds(seed: int) -> None:
    """Set deterministic seeds across NumPy, TensorFlow, and Keras."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def _clean_history(history: keras.callbacks.History) -> dict[str, list[float]]:
    """Convert Keras History values into JSON-serializable Python floats."""
    return {
        key: [round(float(val), 6) for val in vals]
        for key, vals in history.history.items()
    }


def _train_candidates(
    model_family: str,
    candidate_configs: list[dict[str, Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    max_epochs: int,
    patience: int,
    checkpoint_dir: Path,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Train and tune candidate architectures with EarlyStopping and ModelCheckpoint."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    trials: list[dict[str, Any]] = []
    best_result: dict[str, Any] | None = None

    for idx, cfg in enumerate(candidate_configs, start=1):
        _set_seeds(seed)
        keras.backend.clear_session()

        if model_family == "ANN":
            model = build_ann_model(
                input_dim=int(X_train.shape[1]),
                hidden_units=tuple(cfg["hidden_units"]),
                dropout_rate=float(cfg["dropout_rate"]),
                learning_rate=float(cfg["learning_rate"]),
            )
        elif model_family == "LSTM":
            model = build_lstm_model(
                window_size=int(X_train.shape[1]),
                n_features=int(X_train.shape[2]),
                lstm_units=tuple(cfg["lstm_units"]),
                dense_units=int(cfg["dense_units"]),
                dropout_rate=float(cfg["dropout_rate"]),
                learning_rate=float(cfg["learning_rate"]),
            )
        else:
            raise ValueError(f"Unsupported model_family: {model_family}")

        ckpt_path = checkpoint_dir / f"{model_family.lower()}_trial_{idx}.keras"
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True,
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(ckpt_path),
                monitor="val_loss",
                save_best_only=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-5,
            ),
        ]

        start_t = time.perf_counter()
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=max_epochs,
            batch_size=int(cfg["batch_size"]),
            callbacks=callbacks,
            verbose=0,
        )
        elapsed_sec = time.perf_counter() - start_t

        val_pred = model.predict(X_val, verbose=0).reshape(-1)
        val_metrics = compute_regression_metrics(y_val, val_pred)
        test_pred = model.predict(X_test, verbose=0).reshape(-1)

        trial_record = {
            "trial_id": idx,
            "config": cfg,
            "param_count": int(model.count_params()),
            "epochs_ran": int(len(history.history["loss"])),
            "best_val_loss": round(float(min(history.history["val_loss"])), 4),
            "train_time_sec": round(float(elapsed_sec), 3),
            "validation_metrics": val_metrics,
        }
        trials.append(trial_record)

        if best_result is None or val_metrics["rmse"] < best_result["val_metrics"]["rmse"]:
            best_result = {
                "model": model,
                "config": cfg,
                "param_count": int(model.count_params()),
                "train_time_sec": float(elapsed_sec),
                "history": _clean_history(history),
                "val_pred": val_pred,
                "test_pred": test_pred,
                "val_metrics": val_metrics,
            }

    assert best_result is not None
    return best_result, trials


def run_dl_training(config_path: Path | None = None) -> dict[str, Any]:
    """Execute Phase 2 Steps 5-10 end-to-end."""
    config = load_config(config_path)
    p2_cfg = config["phase2"]
    seed = int(config["project"]["random_state"])
    max_epochs = int(p2_cfg["max_epochs"])
    patience = int(p2_cfg["early_stopping_patience"])
    version = str(p2_cfg["model_version"])

    dataset = prepare_cmapss_datasets(config_path=config_path)
    results_dir = resolve_path(p2_cfg["results_dir"])
    ckpt_dir = results_dir / "checkpoints"

    ann_candidates = [
        {"hidden_units": [64, 32], "dropout_rate": 0.2, "learning_rate": 1e-3, "batch_size": 64},
        {"hidden_units": [128, 64], "dropout_rate": 0.2, "learning_rate": 1e-3, "batch_size": 128},
        {"hidden_units": [128, 64, 32], "dropout_rate": 0.2, "learning_rate": 5e-4, "batch_size": 64},
        {"hidden_units": [256, 128, 64], "dropout_rate": 0.15, "learning_rate": 5e-4, "batch_size": 128},
    ]
    lstm_candidates = [
        {"lstm_units": [64], "dense_units": 32, "dropout_rate": 0.2, "learning_rate": 1e-3, "batch_size": 64},
        {"lstm_units": [64, 32], "dense_units": 32, "dropout_rate": 0.2, "learning_rate": 1e-3, "batch_size": 64},
        {"lstm_units": [96, 48], "dense_units": 32, "dropout_rate": 0.2, "learning_rate": 5e-4, "batch_size": 64},
        {"lstm_units": [128, 64], "dense_units": 32, "dropout_rate": 0.2, "learning_rate": 1e-3, "batch_size": 128},
    ]

    best_ann, ann_trials = _train_candidates(
        model_family="ANN",
        candidate_configs=ann_candidates,
        X_train=dataset["X_train_tab"],
        y_train=dataset["y_train"],
        X_val=dataset["X_val_tab"],
        y_val=dataset["y_val"],
        X_test=dataset["X_test_tab"],
        max_epochs=max_epochs,
        patience=patience,
        checkpoint_dir=ckpt_dir,
        seed=seed,
    )
    best_lstm, lstm_trials = _train_candidates(
        model_family="LSTM",
        candidate_configs=lstm_candidates,
        X_train=dataset["X_train_seq"],
        y_train=dataset["y_train"],
        X_val=dataset["X_val_seq"],
        y_val=dataset["y_val"],
        X_test=dataset["X_test_seq"],
        max_epochs=max_epochs,
        patience=patience,
        checkpoint_dir=ckpt_dir,
        seed=seed,
    )

    tuning_report = {
        "max_epochs": max_epochs,
        "early_stopping_patience": patience,
        "ann_trials": ann_trials,
        "best_ann_config": best_ann["config"],
        "lstm_trials": lstm_trials,
        "best_lstm_config": best_lstm["config"],
    }
    with (results_dir / "step7_hyperparameter_tuning.json").open("w", encoding="utf-8") as fh:
        json.dump(tuning_report, fh, indent=2)

    eval_out = evaluate_and_compare_models(
        ann_info=best_ann,
        lstm_info=best_lstm,
        y_val=dataset["y_val"],
        y_test_clipped=dataset["y_test_clipped"],
        y_test_raw=dataset["y_test_raw"],
        results_dir=results_dir,
    )

    # STEP 10: Save trained ANN, LSTM, configs, evaluation results, and version manifest
    models_root = resolve_path(config["paths"]["models_dir"])
    dl_dir = models_root / f"dl_v{version}"
    dl_dir.mkdir(parents=True, exist_ok=True)

    ann_path = dl_dir / "ann_model.keras"
    lstm_path = dl_dir / "lstm_model.keras"
    best_ann["model"].save(ann_path)
    best_lstm["model"].save(lstm_path)

    model_config = {
        "model_version": f"dl-{version}",
        "selected_model": eval_out["selected_model"],
        "random_state": seed,
        "window_size": int(p2_cfg["window_size"]),
        "rul_cap": int(p2_cfg["rul_cap"]),
        "selected_features": dataset["selected_features"],
        "scaler_path": str(dataset["scaler_path"]),
        "best_ann_config": best_ann["config"],
        "best_lstm_config": best_lstm["config"],
        "library_versions": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "keras": str(getattr(keras, "__version__", "unknown")),
            "numpy": importlib_metadata.version("numpy"),
            "scikit-learn": importlib_metadata.version("scikit-learn"),
        },
    }
    with (dl_dir / "model_config.json").open("w", encoding="utf-8") as fh:
        json.dump(model_config, fh, indent=2)

    with (dl_dir / "evaluation_results.json").open("w", encoding="utf-8") as fh:
        json.dump(eval_out["comparison"], fh, indent=2)

    raw_dir = resolve_path(p2_cfg["raw_dir"])
    manifest = {
        "model_version": f"dl-{version}",
        "selected_model": eval_out["selected_model"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": p2_cfg["dataset_name"],
        "dataset_sha256": {
            "train_FD001.txt": _sha256_file(raw_dir / "train_FD001.txt"),
            "test_FD001.txt": _sha256_file(raw_dir / "test_FD001.txt"),
            "RUL_FD001.txt": _sha256_file(raw_dir / "RUL_FD001.txt"),
        },
        "artifacts": [
            "ann_model.keras",
            "lstm_model.keras",
            "model_config.json",
            "evaluation_results.json",
            "model_version.json",
        ],
    }
    with (dl_dir / "model_version.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    (models_root / "latest_dl_version.txt").write_text(version, encoding="utf-8")

    print(f"Best ANN Val Metrics: {best_ann['val_metrics']}")
    print(f"Best LSTM Val Metrics: {best_lstm['val_metrics']}")
    print(f"Selected Winner (by Val RMSE): {eval_out['selected_model']}")
    print(f"Test Metrics (clipped 125): {eval_out['evaluation_results']['test_clipped_125']}")
    print(f"DL Model Bundle Saved To: {dl_dir}")

    return {
        "selected_model": eval_out["selected_model"],
        "dl_dir": str(dl_dir),
        "comparison": eval_out["comparison"],
    }


if __name__ == "__main__":
    run_dl_training()
