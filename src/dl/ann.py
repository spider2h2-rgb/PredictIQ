"""PHASE 2 STEP 5: Artificial Neural Network (ANN) Architecture for RUL Regression."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_ann_model(
    input_dim: int,
    hidden_units: tuple[int, ...] = (128, 64, 32),
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build and compile a feedforward MLP regressor for cycle-level RUL estimation."""
    inputs = keras.Input(shape=(input_dim,), name="sensor_features")
    x = inputs
    for idx, units in enumerate(hidden_units, start=1):
        x = layers.Dense(units, activation="relu", name=f"dense_{idx}")(x)
        if dropout_rate > 0.0:
            x = layers.Dropout(dropout_rate, name=f"dropout_{idx}")(x)

    outputs = layers.Dense(1, activation="linear", name="rul_output")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="PredictIQ_ANN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model
